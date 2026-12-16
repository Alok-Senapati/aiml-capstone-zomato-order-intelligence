"""Build order-time features shared by training and serving.

The saved pipelines retain training restaurant frequencies and fitted
preprocessing. Inference supplies the same raw schema used during training.
"""

from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

INPUTS = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]
NUMERIC = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "peak",
    "hour_sin",
    "hour_cos",
    "restaurant_frequency",
    "rain_distance",
]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]

LEAKAGE = """| Column | Decision at order time |
|---|---|
| order_id | Exclude the transaction identifier. |
| customer_id | Exclude the customer identifier and avoid memorising repeat customers. |
| delivery_time_min | Exclude the realised duration, which is the ETA target. |
| cancelled | Exclude the eventual outcome, which is the cancellation target. |
| refund_issued | Exclude the refund outcome, which is recorded after the order. |
| is_value_outlier | Exclude the audit flag and use the basket value directly. |
| prep_time_min | Keep as the kitchen's current preparation estimate. |
| rider_load | Keep as the order-time dispatch queue snapshot. |"""


@lru_cache(maxsize=1)
def restaurants():
    """Load the restaurant catalog once per process, indexed by restaurant ID."""
    return pd.read_csv("data/restaurants.csv").set_index("restaurant_id")


def build_features(df, freq_counts):
    """Derive features from order inputs and fixed restaurant data.

    Args:
        df (pd.DataFrame): Orders containing the raw columns in INPUTS.
        freq_counts (dict[int, int]): Training order counts keyed by restaurant ID.

    Returns:
        pd.DataFrame: Raw inputs and derived features, indexed like the input orders.
    """
    result = df[INPUTS].join(restaurants(), on="restaurant_id")
    result["hour"] = pd.to_datetime(result["order_ts"]).dt.hour
    result["peak"] = result["hour"].between(19, 21).astype(int)
    # Cyclic coordinates keep the hours on either side of midnight close together.
    result["hour_sin"] = np.sin(result["hour"] * np.pi / 12)
    result["hour_cos"] = np.cos(result["hour"] * np.pi / 12)
    result["restaurant_frequency"] = result["restaurant_id"].map(freq_counts).fillna(0)
    result["rain_distance"] = result["distance_km"] * result["weather"].isin(["rain", "heavy_rain"])
    result["distance_band"] = pd.cut(
        result["distance_km"],
        [-np.inf, 3, 7, np.inf],
        labels=["short", "medium", "long"],
    ).astype(object)
    return result


def preprocessing(train, linear=True):
    """Create unfitted preprocessing steps for a model pipeline.

    Args:
        train (pd.DataFrame): Training orders used to capture restaurant frequencies.
        linear (bool): Drop the first category in each encoded group for linear models.
    """
    # Persist training frequencies with the feature step so serving uses the same counts.
    counts = train["restaurant_id"].value_counts().to_dict()
    numeric = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="first" if linear else None, handle_unknown="ignore", sparse_output=False
                ),
            ),
        ]
    )
    return [
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": counts})),
        (
            "preprocess",
            ColumnTransformer(
                [
                    ("numeric", numeric, NUMERIC),
                    ("category", categorical, CATEGORICAL),
                ],
                verbose_feature_names_out=False,
            ),
        ),
    ]
