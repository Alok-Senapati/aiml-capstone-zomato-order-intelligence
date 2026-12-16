"""Train cancellation candidates and set a cost-based operating threshold."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as SamplingPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import LEAKAGE, preprocessing
from src.reporting import split, table, write
from src.risk import operating_point, sweep


def main():
    """Compare cancellation candidates, choose a cost threshold and save model evidence."""
    train, test = split()
    y, actual = train["cancelled"], test["cancelled"]
    leaky = ["refund_issued", "delivery_time_min"]
    demonstration = LogisticRegression().fit(train[leaky], y)
    auc = roc_auc_score(actual, demonstration.predict_proba(test[leaky])[:, 1])
    folds = StratifiedKFold(5, shuffle=True, random_state=42)
    xgb = XGBClassifier(
        n_estimators=120,
        max_depth=3,
        learning_rate=0.05,
        random_state=42,
        n_jobs=2,
        scale_pos_weight=(y == 0).sum() / y.sum(),
    )
    models = {
        "Logistic": Pipeline(preprocessing(train) + [("model", LogisticRegression())]),
        "Weighted logistic": Pipeline(
            preprocessing(train) + [("model", LogisticRegression(class_weight="balanced"))]
        ),
        "SMOTE logistic": SamplingPipeline(
            preprocessing(train)
            + [("sample", SMOTE(random_state=42)), ("model", LogisticRegression())]
        ),
        "Weighted forest": Pipeline(
            preprocessing(train, False)
            + [
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=150,
                        min_samples_leaf=10,
                        class_weight="balanced",
                        random_state=42,
                        n_jobs=2,
                    ),
                )
            ]
        ),
        "XGBoost": Pipeline(preprocessing(train, False) + [("model", xgb)]),
    }
    metric_names = ["precision", "recall", "f1", "average_precision", "roc_auc"]
    rows = []
    for name, model in models.items():
        scores = cross_validate(
            model, train, y, cv=folds, scoring=metric_names, error_score="raise"
        )
        rows.append(
            dict(
                model=name,
                **{m: scores[f"test_{m}"].mean() for m in metric_names},
                AP_SD=scores["test_average_precision"].std(),
            )
        )
    ranking = pd.DataFrame(rows).sort_values("average_precision", ascending=False)
    winner = ranking.iloc[0]
    gap = winner["average_precision"] - ranking.iloc[1]["average_precision"]
    near_tie = "within" if gap < winner["AP_SD"] else "outside"
    selected = models[winner["model"]]
    # Choose the cutoff on scores from folds that did not train on those orders.
    oof = cross_val_predict(selected, train, y, cv=folds, method="predict_proba")[:, 1]
    costs = sweep(y, oof)
    threshold = float(costs.loc[costs["cost_per_1000"].idxmin(), "threshold"])
    high = (
        float(
            costs.loc[costs["threshold"] >= threshold + 0.1]
            .sort_values(["cost_per_1000", "threshold"])
            .iloc[0]["threshold"]
        )
        if threshold <= 0.85
        else 0.99
    )
    selected.fit(train, y)
    risk = selected.predict_proba(test)[:, 1]
    test_points = pd.DataFrame([operating_point(actual, risk, t) for t in [threshold, 0.5]])
    logistic_points = []
    for name in ["Logistic", "Weighted logistic"]:
        probabilities = models[name].fit(train, y).predict_proba(test)[:, 1]
        logistic_points.append(dict(model=name, **operating_point(actual, probabilities, 0.5)))
    probabilities = models["Logistic"].predict_proba(test.head())[:, 1]
    examples = pd.DataFrame(
        {
            "order_id": test["order_id"].head(),
            "probability": probabilities,
            "prediction": models["Logistic"].predict(test.head()),
        }
    )

    comparisons = []
    for name, options in [("Unpruned", {}), ("Pruned", {"max_depth": 4, "min_samples_leaf": 50})]:
        tree = Pipeline(
            preprocessing(train, False)
            + [("model", DecisionTreeClassifier(random_state=42, **options))]
        ).fit(train, y)
        comparisons.append(
            {
                "Tree": name,
                "Train AP": average_precision_score(y, tree.predict_proba(train)[:, 1]),
                "Test AP": average_precision_score(actual, tree.predict_proba(test)[:, 1]),
            }
        )
    impurity = 1 - y.value_counts(normalize=True).pow(2).sum()
    assert abs(tree["model"].tree_.impurity[0] - impurity) < 1e-9
    rules = export_text(
        tree["model"], feature_names=list(tree["preprocess"].get_feature_names_out())
    )

    explanation_model = models["XGBoost"].fit(train, y)
    transformed = explanation_model[:-1].transform(test)
    estimator = explanation_model["model"]
    names = explanation_model["preprocess"].get_feature_names_out()
    contributions = shap.TreeExplainer(estimator)(transformed)
    importance = pd.Series(abs(contributions.values).mean(axis=0), index=names).nlargest(5)
    margin = estimator.predict(transformed, output_margin=True)
    positions = np.argsort(margin)
    explanations = []
    for group, i in [
        ("Highest", positions[-1]),
        ("Median", positions[len(positions) // 2]),
        ("Lowest", positions[0]),
    ]:
        effect = contributions.values[i]
        base = contributions.base_values[i]
        assert abs(base + effect.sum() - margin[i]) <= 1e-4
        top = np.argsort(abs(effect))[-3:][::-1]
        direction = "raised" if effect[top[0]] > 0 else "lowered"
        explanations.append(
            dict(
                risk=group,
                order=test.iloc[i]["order_id"],
                base=base,
                raw_margin=margin[i],
                contributions=", ".join(f"{names[j]} {effect[j]:+.4f}" for j in top),
                interpretation=f"{names[top[0]]} {direction} this order's estimated risk most.",
            )
        )
    Path("models").mkdir(exist_ok=True)
    path = Path("models/cancel_pipeline.joblib")
    joblib.dump(selected, path, compress=3)
    assert path.stat().st_size < 25_000_000
    Path("models/cancel_threshold.json").write_text(
        json.dumps(
            {"threshold": threshold, "high_threshold": high, "model": winner["model"]}, indent=2
        )
        + "\n"
    )
    pr_auc = average_precision_score(actual, risk)
    write(
        "reports/partB_cancel_risk.md",
        "# Cancellation risk",
        f"A cancellation is class 1. Training has {y.sum():,} positives and {(1 - y).sum():,} negatives. "
        f"Test has {actual.sum():,} positives and {(1 - actual).sum():,} negatives. "
        f"Never flagging gives accuracy {1 - actual.mean():.4f} and no-skill AP {actual.mean():.4f}. "
        "Accuracy rewards predicting the majority class. ROC-AUC gives weight to correctly ranking "
        "negatives, while average precision shows how many flagged orders are useful as recall changes.",
        f"Leaky logistic ROC-AUC was {auc:.4f}.",
        LEAKAGE,
        "## Logistic checks",
        table(pd.DataFrame(logistic_points)),
        table(examples),
        "The confusion-matrix precision, recall and F1 agree with the library.",
        "## Five-fold comparison",
        table(ranking),
        f"{winner['model']} leads by {gap:.4f} AP, {near_tie} one fold standard deviation "
        f"({winner['AP_SD']:.4f}). SMOTE runs on the fitted fold only.",
        "## Decision tree pruning",
        table(pd.DataFrame(comparisons)),
        f"Manual root Gini agrees with the library at {impurity:.6f}. The train-test AP gap changed "
        f"from {comparisons[0]['Train AP'] - comparisons[0]['Test AP']:.4f} "
        f"to {comparisons[1]['Train AP'] - comparisons[1]['Test AP']:.4f}.",
        "```text\n" + rules + "```",
        "## Business operating point",
        "Out-of-fold scores choose the minimum INR cost per 1,000 orders, charging INR 120 "
        "per missed cancellation and INR 15 per unnecessary confirmation.",
        table(costs),
        f"Test AP {pr_auc:.4f}.",
        table(test_points),
        "## XGBoost explanations",
        table(importance.rename("mean absolute SHAP").rename_axis("feature").reset_index()),
        table(pd.DataFrame(explanations)),
        "SHAP additivity passed on all three raw margins (log-odds).",
    )
    print(
        f"Cancel {winner['model']}; AP {pr_auc:.4f}; threshold {threshold:.2f}; "
        f"manual metrics, root Gini and three SHAP additivity checks passed"
    )


if __name__ == "__main__":
    main()
