"""Generate release evidence, fairness and drift from the held-out orders."""

import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.metrics import average_precision_score, root_mean_squared_error

from app.main import app
from mlops.drift import compare, simulate_shift
from mlops.monitoring import LOG, monitor
from src.features import INPUTS
from src.reporting import split, table, write
from src.risk import operating_point

PRIVACY = {
    "orders.csv": (
        "order_id, customer_id, restaurant_id",
        "order_ts, city, order_value_inr, distance_km",
        "items, prep_time_min, rider_load, weather, payment_mode, promo_used, delivery_time_min, cancelled, refund_issued",
    ),
    "restaurants.csv": ("restaurant_id", "cuisine, rating, avg_prep_min, price_tier", ""),
    "customers.csv": (
        "customer_id",
        "city, monthly_orders, avg_order_value_inr, promo_share, late_night_share",
        "",
    ),
    "anomaly_truth.csv": ("order_id", "", ""),
    "interactions.csv": ("user_id, restaurant_id", "rating", ""),
    "tickets.csv": ("ticket_id", "text", "category"),
    "help_center.json": ("", "", "doc_id, text"),
    "golden_set.json": ("", "", "question, expected_doc_id"),
}


def capture(module, *args, expected=0):
    """Run a module in a child process and record stdout with its checked exit status.

    Args:
        module (str): Importable module to invoke with python -m.
        *args (str): Arguments passed to the module.
        expected (int): Required process exit code.
    """
    command = [sys.executable, "-m", module, *args]
    run = subprocess.run(command, capture_output=True, text=True, check=False)
    assert run.returncode == expected, run.stdout + run.stderr
    display_command = " ".join(["python", "-m", module, *args])
    return f"```text\n{display_command}\n{run.stdout.strip()}\nexit {run.returncode}\n```"


def request_evidence(test):
    """Send 200 valid requests and summarize this run's metrics and JSONL events.

    Args:
        test (pd.DataFrame): Held-out orders supplying complete prediction requests.
    """
    orders = test.dropna(subset=INPUTS)[INPUTS].head(200).to_dict(orient="records")
    # Read only events added by this simulation, even when the log already exists.
    offset = LOG.stat().st_size if LOG.exists() else 0
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        for i, order in enumerate(orders):
            route = "/predict/eta" if i % 2 == 0 else "/predict/cancel-risk"
            assert client.post(route, json=order).status_code == 200
        metrics = client.get("/metrics").json()
    with LOG.open("rb") as handle:
        handle.seek(offset)
        logs = handle.read().decode().splitlines()
    assert len(logs) == len(orders) == metrics["total_predictions"] == 200
    assert monitor.metrics()["total_errors"] == 0
    assert all(
        set(json.loads(line))
        == {"timestamp", "endpoint", "model_version", "prediction", "confidence", "latency_ms"}
        for line in logs
    )
    return table(pd.DataFrame([metrics])), "```jsonl\n" + "\n".join(logs[:20]) + "\n```"


def responsible(train, test, plain, shifted):
    """Write model cards, fairness and privacy findings, and the intervention policy.

    Args:
        train (pd.DataFrame): Training split supplied by the release verification flow.
        test (pd.DataFrame): Held-out orders used to calculate model and fairness metrics.
        plain (pd.DataFrame): Input drift results on the original held-out data.
        shifted (pd.DataFrame): Input drift results after the simulated shift.
    """
    eta = joblib.load("models/eta_pipeline.joblib")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    settings = json.loads(Path("models/cancel_threshold.json").read_text())
    low, high = settings["threshold"], settings["high_threshold"]
    eta_prediction = eta.predict(test)
    risk = cancel.predict_proba(test)[:, 1]
    actual = test.cancelled.to_numpy()
    total = operating_point(actual, risk, low)
    eta_rows, risk_rows = [], []
    for city, rows in test.groupby("city"):
        indexes = rows.index
        score = operating_point(actual[indexes], risk[indexes], low)
        eta_rows.append(
            dict(
                city=city,
                orders=len(rows),
                RMSE=root_mean_squared_error(rows.delivery_time_min, eta_prediction[indexes]),
            )
        )
        risk_rows.append(
            dict(
                city=city,
                orders=len(rows),
                positives=rows.cancelled.sum(),
                selection_rate=(risk[indexes] >= low).mean(),
                true_positive_rate=score["recall"],
                false_positive_rate=score["FP"] / max(1, score["FP"] + score["TN"]),
                precision=score["precision"],
            )
        )
    fairness = pd.DataFrame(risk_rows)
    parity = fairness.selection_rate.max() - fairness.selection_rate.min()
    opportunity = fairness.true_positive_rate.max() - fairness.true_positive_rate.min()
    ratio = fairness.selection_rate.min() / fairness.selection_rate.max()
    bands = []
    for name, mask, action in [
        ("Below cutoff", risk < low, "No action"),
        ("Confirmation band", (risk >= low) & (risk < high), "Proactive message"),
        ("High band", risk >= high, "Human support call"),
    ]:
        bands.append(
            dict(
                band=name,
                action=action,
                orders_per_1000=mask.mean() * 1000,
                false_actions_per_1000=(mask & (actual == 0)).mean() * 1000
                if name != "Below cutoff"
                else 0,
                missed_cancellations_per_1000=(mask & (actual == 1)).mean() * 1000
                if name == "Below cutoff"
                else 0,
            )
        )
    privacy = []
    for file, classes in PRIVACY.items():
        for group, columns in zip(
            ["Direct identifier", "Quasi-identifier", "Non-identifying"], classes, strict=True
        ):
            privacy.extend(
                dict(file=file, field=column, classification=group)
                for column in columns.split(", ")
                if column
            )
    write(
        "docs/model_card_eta.md",
        "# ETA model card",
        "Intended use is an order-time estimate in the app for the five synthetic cities. "
        "The model uses the 9,568 orders in the Part A training split and the restaurant catalog.",
        f"Overall held-out RMSE {root_mean_squared_error(test.delivery_time_min, eta_prediction):.3f} minutes.",
        table(pd.DataFrame(eta_rows)),
        "A point estimate can be unreliable on unusual routes or missing distance. "
        "Review error across neighbourhoods and weather before using the estimates in a live product.",
    )
    write(
        "docs/model_card_cancel_risk.md",
        "# Cancellation risk model card",
        f"Use the score for confirmation or human review, with cutoff {low:.2f}. "
        "Training uses the synthetic Part A split. The threshold comes from training out-of-fold costs.",
        f"Held-out average precision {average_precision_score(actual, risk):.4f}; "
        f"cost INR {total['cost_per_1000']:.2f} per thousand.",
        table(fairness),
        "The score is model output under class weighting. Review calibration and subgroup "
        "stability before using it for higher-stakes actions. Customers retain access to support.",
    )
    write(
        "reports/partE_serving_and_responsible_ai.md",
        "# Serving and responsible AI",
        "## Drift against training",
        table(plain),
        "## Drift after simulation",
        table(shifted),
        "Monitor inputs with PSI at least 0.10 and verify upstream collection when PSI exceeds 0.20. "
        "If significant drift persists over two windows and labelled performance falls below a gate, "
        "investigate and retrain on a representative sample.",
        "## Fairness at the operating threshold",
        table(fairness),
        f"Demographic parity difference {parity:.4f}; equal-opportunity difference {opportunity:.4f}; "
        f"selection ratio {ratio:.4f} ({'flagged' if ratio < 0.8 else 'above the 0.80 alert level'}). "
        "Small positive counts make city recall sensitive to a few orders. Test post-hoc calibration "
        "with more data per city, accepting that changing the operating point could raise total cost.",
        "## Privacy",
        table(pd.DataFrame(privacy)),
        "The identifiers refer directly to records or entities inside this corpus. Real customer "
        "ticket text would require separate review because it can include contact details. "
        "Pseudonymisation substitutes an identifier with a token that can still be linked using "
        "additional information. Anonymisation removes or generalises identifying information "
        "so the person cannot reasonably be reidentified. Keep identifiers and request bodies "
        "out of prediction logs since reliability can be measured from aggregates.",
        "## Human oversight",
        f"The training cost sweep chooses {low:.2f} for proactive action. The upper cutoff {high:.2f} "
        "is the lowest-cost sweep point at least 0.10 above the primary cutoff, reserving calls for higher scores.",
        table(pd.DataFrame(bands)),
        "The exercise prices unnecessary outreach at INR 15 and missed cancellations at INR 120. "
        "Those are proxies for both outreach tiers until message and call costs are measured.",
    )


def main():
    """Verify the release and record API, monitoring and drift evidence."""
    verification_log = Path("docs/verification_log.md")
    # Retain manually captured container and reproduction evidence in the required log.
    manual_evidence = ""
    if verification_log.exists():
        _, heading, notes = verification_log.read_text(encoding="utf-8").partition(
            "\n## Container\n"
        )
        manual_evidence = (heading + notes).strip()
    api = capture("tests.api_checks")
    gates = capture("mlops.pipeline_gates")
    failing = capture("mlops.pipeline_gates", "--demonstrate-failure", expected=1)
    train, test = split()
    plain = compare(train, test)
    shifted = compare(train, simulate_shift(test))
    assert plain.PSI.max() <= 0.2
    assert shifted.set_index("feature").loc["distance_km", "PSI"] > 0.2
    responsible(train, test, plain, shifted)
    metrics, logs = request_evidence(test)
    write(
        verification_log,
        "# Verification log",
        "## API contract",
        api,
        "## Release gates",
        gates,
        failing,
        "The configurable minimum support is 5% here because rare cancellations need a lower "
        "threshold than more common events and still need enough examples to evaluate.",
        "## Local request simulation",
        "200 sequential TestClient prediction requests.",
        metrics,
        "ETA confidence is the training-validation share within 10 minutes. Risk confidence is "
        "the larger model score for cancellation or completion. Both are monitoring signals.",
        "P99 captures slow responses that affect the experience of customers in the tail even "
        "when the average looks healthy.",
        logs,
        "## Drift results",
        table(plain),
        table(shifted),
        *([manual_evidence] if manual_evidence else []),
    )
    print(
        "Serving verification passed: API parity, gate success and failure, 200 requests and drift assertions"
    )


if __name__ == "__main__":
    main()
