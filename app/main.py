"""Serve the fitted order models and local support assistant."""

import hashlib
import json
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, Field

from app.support import answer
from mlops.monitoring import monitor
from src.features import INPUTS


class Order(BaseModel):
    """Validate a single order using order-time inputs and supported categories."""

    restaurant_id: int = Field(gt=0)
    order_ts: datetime
    city: Literal["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0, allow_inf_nan=False)
    distance_km: float = Field(gt=0, allow_inf_nan=False)
    prep_time_min: float = Field(gt=0, allow_inf_nan=False)
    rider_load: float = Field(ge=0, allow_inf_nan=False)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class Question(BaseModel):
    """Validate the support question and bound its length before model calls."""

    question: str = Field(min_length=1, max_length=1000)


@asynccontextmanager
async def lifespan(app):
    """Load trusted artifacts, model versions and operating settings at startup.

    Args:
        app (FastAPI): Application whose state receives the artifacts and settings.
    """
    app.state.pipelines = {}
    app.state.versions = {}
    for name in ["eta", "cancel"]:
        path = Path("models") / f"{name}_pipeline.joblib"
        app.state.pipelines[name] = joblib.load(path)
        app.state.versions[name] = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    app.state.threshold = json.loads(Path("models/cancel_threshold.json").read_text())["threshold"]
    app.state.eta_coverage = json.loads(Path("models/eta_quality.json").read_text())[
        "validation_coverage"
    ]
    yield


app = FastAPI(title="Order Intelligence", lifespan=lifespan)


@app.get("/")
def welcome():
    """Return the public service name."""
    return {"message": "Zomato Order Intelligence capstone"}


@app.get("/health")
def health():
    """Return the health response once startup has loaded the models."""
    return {"status": "ok"}


@app.get("/info")
def info(request: Request):
    """Publish active model versions and the raw feature names the API expects.

    Args:
        request (Request): Incoming request providing access to application state.
    """
    return {
        name: {
            "model": type(pipe["model"]).__name__,
            "version": request.app.state.versions[name],
            "features": INPUTS,
        }
        for name, pipe in request.app.state.pipelines.items()
    }


@app.get("/metrics")
def metrics():
    """Expose the process-local prediction metrics."""
    return monitor.metrics()


@app.middleware("http")
async def capture_predictions(request, call_next):
    """Measure prediction requests, including validation failures and server errors.

    Args:
        request (Request): Incoming HTTP request.
        call_next (Callable[[Request], Awaitable[Response]]): Next handler in the chain.
    """
    name = {"/predict/eta": "eta", "/predict/cancel-risk": "cancel"}.get(request.url.path)
    if request.method != "POST" or name is None:
        return await call_next(request)
    started = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        data = getattr(request.state, "prediction", {})
        monitor.record(
            request.url.path,
            request.app.state.versions[name],
            data.get("score"),
            data.get("confidence"),
            (perf_counter() - started) * 1000,
            flag=data.get("flag"),
            error=status >= 400,
        )


@app.post("/predict/eta")
def eta(order: Order, request: Request):
    """Return a delivery estimate in minutes and its model version.

    Args:
        order (Order): Validated inputs for one order.
        request (Request): Request that carries model state and prediction telemetry.
    """
    state = request.app.state
    score = float(state.pipelines["eta"].predict(pd.DataFrame([order.model_dump()]))[0])
    request.state.prediction = {"score": score, "confidence": state.eta_coverage}
    return {"eta_minutes": score, "model_version": state.versions["eta"]}


@app.post("/predict/cancel-risk")
def cancellation(order: Order, request: Request):
    """Return a cancellation score and the flag from the saved inclusive threshold.

    Args:
        order (Order): Validated inputs for one order.
        request (Request): Request that carries model state and prediction telemetry.
    """
    state = request.app.state
    score = float(state.pipelines["cancel"].predict_proba(pd.DataFrame([order.model_dump()]))[0, 1])
    flag = int(score >= state.threshold)
    request.state.prediction = {"score": score, "confidence": max(score, 1 - score), "flag": flag}
    return {
        "cancel_probability": score,
        "flag": flag,
        "threshold": state.threshold,
        "model_version": state.versions["cancel"],
    }


@app.post("/support/ask")
def ask(question: Question):
    """Return a guarded support response, its source IDs and guardrail decisions.

    Args:
        question (Question): Validated support payload.
    """
    return answer(question.question)
