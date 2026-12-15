"""Compare reference inputs to held-out and simulated shifted orders."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER = ["clear", "rain", "heavy_rain", "missing"]


def psi(expected, actual):
    """Compute population stability index from corresponding reference and current bin counts.

    Args:
        expected (ArrayLike): Reference counts by bin.
        actual (ArrayLike): Current counts for the same bins, in the same order.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected = expected / expected.sum()
    actual = actual / actual.sum()
    expected = np.where(expected == 0, 1e-4, expected)
    actual = np.where(actual == 0, 1e-4, actual)
    return np.sum((actual - expected) * np.log(actual / expected))


def compare(reference, current):
    """Measure KS statistics and PSI against training quantiles and weather frequencies.

    Args:
        reference (pd.DataFrame): Training inputs used to define bins and expected shares.
        current (pd.DataFrame): Inputs to compare with the reference.

    Returns:
        pd.DataFrame: One row per feature with statistics and a PSI-based drift status.
    """
    rows = []
    for name in NUMERIC:
        left, right = reference[name].dropna(), current[name].dropna()
        # Merge repeated quantiles and keep values beyond the reference range in the outer bins.
        edges = np.unique(left.quantile(np.linspace(0, 1, 11)).to_numpy())
        edges = np.concatenate(([-np.inf], edges[1:-1], [np.inf]))
        ks = ks_2samp(left, right)
        rows.append(
            {
                "feature": name,
                "bins": len(edges) - 1,
                "KS": ks.statistic,
                "p": ks.pvalue,
                "PSI": psi(np.histogram(left, edges)[0], np.histogram(right, edges)[0]),
            }
        )
    expected, actual = [
        frame.weather.fillna("missing").value_counts().reindex(WEATHER, fill_value=0)
        for frame in [reference, current]
    ]
    rows.append({"feature": "weather", "bins": len(WEATHER), "PSI": psi(expected, actual)})
    result = pd.DataFrame(rows)
    result["status"] = np.select(
        [result.PSI < 0.1, result.PSI <= 0.2], ["no drift", "monitor"], default="significant drift"
    )
    return result


def simulate_shift(current):
    """Return a copy with distances raised by 4 km and about 25% heavy rain.

    Args:
        current (pd.DataFrame): Order inputs to copy before applying the simulated shift.
    """
    shifted = current.copy()
    shifted["distance_km"] += 4
    candidates = shifted.index[shifted.weather.ne("heavy_rain")]
    count = round(len(shifted) * 0.25) - shifted.weather.eq("heavy_rain").sum()
    shifted.loc[
        np.random.default_rng(42).choice(candidates, size=count, replace=False), "weather"
    ] = "heavy_rain"
    return shifted
