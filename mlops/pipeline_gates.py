"""Fail a release when its data, held-out scores or predictions violate a gate."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.reporting import split


def assess(deliberate_failure=False, min_share=0.05):
    """Evaluate data quality, held-out model quality and prediction constraints.

    Args:
        deliberate_failure (bool): Make basket size constant in memory for a negative test.
        min_share (float): Minimum training share required for the minority class.

    Returns:
        A mapping from each gate to its failure messages. Empty lists indicate a pass.
    """
    train, test = split()
    if deliberate_failure:
        train["items"] = 1
    eta = joblib.load("models/eta_pipeline.joblib")
    cancel = joblib.load("models/cancel_pipeline.joblib")
    expected = {"eta": 30, "cancel": 35}
    checks = {}
    data = []
    for name, model in [("eta", eta), ("cancel", cancel)]:
        transformed = model[:-1].transform(train)
        if not np.isfinite(transformed).all():
            data.append(f"{name} contains missing or nonfinite transformed values")
        if transformed.shape[1] != expected[name]:
            data.append(
                f"{name} feature count {transformed.shape[1]} differs from {expected[name]}"
            )
        names = model["preprocess"].get_feature_names_out()
        constant = names[np.ptp(transformed, axis=0) == 0]
        if len(constant):
            data.append(f"{name} constant feature: {', '.join(constant)}")
    target = train["cancelled"]
    if set(target.unique()) != {0, 1}:
        data.append("cancelled target is not binary")
    if target.value_counts(normalize=True).min() < min_share:
        data.append(f"minority share is below {min_share:.1%}")
    checks["data quality"] = data
    eta_pred = eta.predict(test)
    prob = cancel.predict_proba(test)[:, 1]
    baseline = root_mean_squared_error(
        test.delivery_time_min, np.full(len(test), train.delivery_time_min.mean())
    )
    model_reasons = []
    if root_mean_squared_error(test.delivery_time_min, eta_pred) > 0.7 * baseline:
        model_reasons.append("ETA RMSE improvement below 30%")
    if not np.isfinite(prob).all():
        model_reasons.append("nonfinite cancellation probabilities")
    elif average_precision_score(test.cancelled, prob) < 2 * test.cancelled.mean():
        model_reasons.append("cancellation AP below twice the positive rate")
    checks["model"] = model_reasons
    threshold = json.loads(Path("models/cancel_threshold.json").read_text())["threshold"]
    flags = (prob >= threshold).astype(int)
    output = []
    if not np.isin(flags, [0, 1]).all():
        output.append("cancellation flags outside {0, 1}")
    if not np.all(eta_pred > 0):
        output.append("nonpositive ETA")
    checks["output"] = output
    return checks


def main():
    """Run the release checks and exit with status 1 if any gate fails."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--demonstrate-failure", action="store_true")
    parser.add_argument("--min-share", type=float, default=0.05)
    args = parser.parse_args()
    checks = assess(args.demonstrate_failure, args.min_share)
    for name, reasons in checks.items():
        print(f"{name}: {'FAIL - ' + '; '.join(reasons) if reasons else 'PASS'}")
    raise SystemExit(int(any(checks.values())))


if __name__ == "__main__":
    main()
