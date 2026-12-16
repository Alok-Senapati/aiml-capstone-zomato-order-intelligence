"""Compare ETA models on training data and evaluate the selected pipeline."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.features import LEAKAGE, preprocessing
from src.reporting import split, table, write

TARGET = "delivery_time_min"
SCORE = "neg_root_mean_squared_error"


def main():
    """Compare ETA pipelines on training folds, then save and evaluate the selected model."""
    train, test = split()
    fit, val = train_test_split(train, test_size=0.2, random_state=42)
    y, y_val, y_test = fit[TARGET], val[TARGET], test[TARGET]
    folds = KFold(5, shuffle=True, random_state=42)
    penalty = np.logspace(-4, 2, 8)
    candidates = [
        ("Linear", LinearRegression(), {}, True),
        ("KNN", KNeighborsRegressor(), {"n_neighbors": list(range(3, 32, 2))}, True),
        ("Ridge", Ridge(), {"alpha": penalty}, True),
        ("Lasso", Lasso(max_iter=15000), {"alpha": penalty}, True),
        ("ElasticNet", ElasticNet(max_iter=15000), {"alpha": penalty}, True),
        (
            "Forest",
            RandomForestRegressor(
                n_estimators=120, min_samples_leaf=8, oob_score=True, random_state=42, n_jobs=2
            ),
            {},
            False,
        ),
        (
            "XGBoost",
            XGBRegressor(random_state=42, n_jobs=2),
            {
                "max_depth": [2, 3, 4, 5],
                "learning_rate": [0.03, 0.06, 0.12],
                "n_estimators": [100, 200, 300],
                "min_child_weight": [1, 5],
            },
            False,
        ),
    ]
    version = hashlib.sha256(Path("data/train.csv").read_bytes()).hexdigest()
    rows, fitted = [], {}
    for name, estimator, grid, linear in candidates:
        pipe = Pipeline(preprocessing(train, linear=linear) + [("model", estimator)])
        params = {f"model__{key}": value for key, value in grid.items()}
        options = dict(scoring=SCORE, cv=folds, refit=False, error_score="raise")
        search = (
            RandomizedSearchCV(pipe, params, n_iter=20, random_state=42, **options)
            if name == "XGBoost"
            else GridSearchCV(pipe, params, **options)
        )
        search.fit(fit, y)
        for index, config in enumerate(search.cv_results_["params"]):
            pipe.set_params(**config).fit(fit, y)
            row = dict(
                run_id=f"ETA-{len(rows) + 1:03d}",
                model=name,
                data_version=version,
                params_json=json.dumps(config),
                cv_rmse_mean=-search.cv_results_["mean_test_score"][index],
                cv_rmse_std=search.cv_results_["std_test_score"][index],
                val_rmse=root_mean_squared_error(y_val, pipe.predict(val)),
                test_rmse=None,
                test_mae=None,
                test_r2=None,
                notes="Training only",
            )
            rows.append(row)
        config = search.best_params_
        fitted[name] = pipe.set_params(**config).fit(fit, y)
    linear = fitted["Linear"]
    design = linear[:-1].transform(fit)
    rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(design)), design]))
    assert rank == design.shape[1] + 1
    names = linear["preprocess"].get_feature_names_out()
    coefficients = pd.Series(linear["model"].coef_, index=names)
    largest = coefficients.loc[coefficients.abs().nlargest(3).index]
    lasso = fitted["Lasso"]
    zero = lasso["preprocess"].get_feature_names_out()[lasso["model"].coef_ == 0]
    forest = fitted["Forest"]
    oob = forest["model"].oob_score_
    val_r2 = forest.score(val, y_val)
    forest_test = forest.score(test, y_test)
    impurity = pd.Series(
        forest["model"].feature_importances_, index=forest["preprocess"].get_feature_names_out()
    )
    perm = permutation_importance(
        forest["model"],
        forest[:-1].transform(val),
        y_val,
        scoring=SCORE,
        n_repeats=4,
        random_state=42,
    )
    permutation = pd.Series(perm.importances_mean, index=impurity.index)

    xgb = fitted["XGBoost"]
    config = xgb["model"].get_params()
    # This fixed validation set supports early stopping outside the CV search.
    config.update(n_estimators=800, early_stopping_rounds=20)
    early = XGBRegressor(**config).fit(
        xgb[:-1].transform(fit), y, eval_set=[(xgb[:-1].transform(val), y_val)], verbose=False
    )
    early_rmse = root_mean_squared_error(y_val, early.predict(xgb[:-1].transform(val)))

    winner = min(rows, key=lambda row: row["val_rmse"])
    selected = fitted[winner["model"]].set_params(**json.loads(winner["params_json"]))
    selected.fit(fit, y)
    tolerance = 10
    coverage = float((abs(y_val - selected.predict(val)) <= tolerance).mean())
    selected.fit(train, train[TARGET])
    pred = selected.predict(test)
    baseline = root_mean_squared_error(
        y_test, DummyRegressor().fit(train, train[TARGET]).predict(test)
    )
    rmse = root_mean_squared_error(y_test, pred)
    rows.append(
        dict(
            winner,
            run_id="FINAL",
            test_rmse=rmse,
            test_mae=mean_absolute_error(y_test, pred),
            test_r2=r2_score(y_test, pred),
            notes="Refit on all training orders after validation selection",
        )
    )
    Path("experiments").mkdir(exist_ok=True)
    history = pd.DataFrame(rows)
    history.to_csv("experiments/experiment_log.csv", index=False)
    Path("models").mkdir(exist_ok=True)
    Path("models/eta_quality.json").write_text(
        json.dumps(
            {"validation_tolerance_min": tolerance, "validation_coverage": coverage}, indent=2
        )
        + "\n"
    )
    path = Path("models/eta_pipeline.joblib")
    joblib.dump(selected, path, compress=3)
    assert path.stat().st_size < 25_000_000
    assert np.allclose(joblib.load(path).predict(test.head()), pred[:5])
    residual = y_test - pred
    comparison = test.assign(residual=residual, squared=residual**2)
    band = pd.cut(test["distance_km"], [-np.inf, 3, 7, np.inf], labels=["Short", "Medium", "Long"])
    comparison["Distance band"] = band.astype(object).fillna("Distance missing")

    def segments(key):
        """Aggregate held-out errors and residual spread for each value of a segment key.

        Args:
            key (str): Column used to group held-out orders.
        """
        return (
            comparison.groupby(key)
            .agg(
                orders=("squared", "size"),
                RMSE=("squared", lambda x: np.sqrt(x.mean())),
                residual_SD=("residual", "std"),
            )
            .reset_index()
        )

    by_distance = segments("Distance band")
    worst = by_distance.loc[by_distance["RMSE"].idxmax(), "Distance band"]
    spread = by_distance.set_index("Distance band")["residual_SD"]
    pattern = (
        "widens with distance"
        if spread["Short"] < spread["Medium"] < spread["Long"]
        else "does not widen monotonically"
    )
    linear_encoder = linear["preprocess"].named_transformers_["category"]["onehot"]
    baselines = ", ".join(str(categories[0]) for categories in linear_encoder.categories_)
    write(
        "reports/partB_eta_model.md",
        "# Delivery-time estimate",
        f"Predict the continuous delivery time in minutes using order-time inputs. "
        f"The training-mean baseline had test RMSE {baseline:.3f} minutes. The goal was a 30% reduction. "
        f"{winner['model']} reached {rmse:.3f} minutes, a {1 - rmse / baseline:.1%} reduction.",
        "## Feature availability",
        LEAKAGE,
        "Restaurant counts use the full training split and no target. Each fold fits its own "
        "imputer, scaler and encoder. The linear design includes an intercept.",
        f"Design rank {rank}/{design.shape[1] + 1}. Baseline categories in encoder order are {baselines}.",
        "### Largest linear coefficients",
        table(largest.rename("minutes").rename_axis("feature").reset_index()),
        "Numeric coefficients are minutes per training standard deviation. Each dummy's "
        "coefficient is the difference from its baseline category at fixed other inputs.",
        "## Training comparisons",
        "Five shuffled training folds rank hyperparameters. One fixed training-only validation "
        "split ranks the candidate configurations before the final refit. The random XGBoost "
        "search samples 20 configurations.",
        table(
            history[["run_id", "model", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse"]]
        ),
        f"Lasso set {len(zero)} coefficients to zero: {', '.join(zero) or 'none'}. "
        "Its L1 penalty has a corner at zero; Ridge's smooth L2 penalty shrinks continuously.",
        f"Forest R² was {oob:.4f} out of bag, {val_r2:.4f} on validation, and {forest_test:.4f} on test. "
        f"XGBoost early stopping selected iteration {early.best_iteration} (zero-based), "
        f"with validation RMSE {early_rmse:.3f}.",
        "### Forest impurity importance",
        table(impurity.nlargest(5).rename("importance").rename_axis("feature").reset_index()),
        "### Forest permutation importance",
        table(permutation.nlargest(5).rename("importance").rename_axis("feature").reset_index()),
        "Impurity measures the splits chosen by the model. Permutation measures the loss of "
        "predictive accuracy after shuffling a column and can redistribute credit among correlated features.",
        "## Held-out errors",
        f"On the training-only validation split, {coverage:.1%} of ETA predictions were "
        f"within {tolerance} minutes. The service logs that aggregate rate with ETA predictions.",
        f"Residual mean {residual.mean():.3f} minutes and standard deviation {residual.std():.3f}. "
        f"MAE is {mean_absolute_error(y_test, pred):.3f} minutes. RMSE emphasises large misses.",
        table(segments("city")),
        "Short is up to 3 km, medium is above 3 through 7 km, and long is above 7 km.",
        table(by_distance),
        f"The residual spread {pattern}. Use a range informed by the distance band when presenting ETA. "
        f"The largest band RMSE occurs in {worst.lower()}. Synthetic traffic and dispatch patterns "
        "limit what these figures say about live orders.",
        f"Pipeline SHA-256: `{hashlib.sha256(path.read_bytes()).hexdigest()}`. "
        f"Size is {path.stat().st_size:,} bytes. Load joblib artifacts only from a trusted source.",
    )
    print(
        f"ETA rank {rank}/{design.shape[1] + 1}; baseline {baseline:.3f}; test RMSE {rmse:.3f}; "
        f"{winner['model']} pipeline {path.stat().st_size:,} bytes"
    )


if __name__ == "__main__":
    main()
