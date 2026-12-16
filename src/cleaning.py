"""Clean orders and prepare the training and test splits for Part A."""

from pathlib import Path

import pandas as pd
from pandas.api.types import is_numeric_dtype

PROJECT_DIRECTORY = Path(__file__).resolve().parents[1]
DATA_DIRECTORY = PROJECT_DIRECTORY / "data"
ORDERS_DATASET = DATA_DIRECTORY / "orders.csv"
AUDIT_REPORT = PROJECT_DIRECTORY / "reports" / "partA_data_audit.md"

CITIES = ("Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune")
NUMERIC_IMPUTATION_COLUMNS = ("distance_km", "prep_time_min", "rider_load")
MISSING_COLUMNS = (*NUMERIC_IMPUTATION_COLUMNS, "weather")
ORDER_START = pd.Timestamp("2026-01-01 00:00")
ORDER_END = pd.Timestamp("2026-04-30 23:59")


def load_orders() -> pd.DataFrame:
    """Read raw orders while preserving the literal NA weather marker for the audit."""
    return pd.read_csv(ORDERS_DATASET, keep_default_na=False, na_values=[""])


def parse_order_timestamps(values: pd.Series) -> pd.Series:
    """Parse the two supported timestamp formats without guessing day/month order.

    The returned series keeps the input index and represents invalid dates as NaT.

    Args:
        values (pd.Series): Strings in one of the supported source formats.
    """
    values = values.astype("string").str.strip()
    day_first = values.str.contains("/", regex=False, na=False)
    parsed = pd.Series(pd.NaT, index=values.index, dtype="datetime64[ns]")
    parsed.loc[~day_first] = pd.to_datetime(
        values.loc[~day_first], format="%Y-%m-%d %H:%M", errors="coerce"
    )
    parsed.loc[day_first] = pd.to_datetime(
        values.loc[day_first], format="%d/%m/%Y %H:%M", errors="coerce"
    )
    return parsed


def audit_row(step: str, df: pd.DataFrame) -> str:
    """Format one Markdown row with order count and missing model-input cells.

    Args:
        step (str): Display label for the cleaning step.
        df (pd.DataFrame): Orders at that step, including the audited input columns.
    """
    missing = df[list(MISSING_COLUMNS)].isna().sum().sum()
    return f"| {step} | {len(df):,} | {missing:,} |"


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize and validate raw orders, then start the Markdown audit report.

    Args:
        df (pd.DataFrame): Raw orders with the source CSV column names.

    Returns:
        A cleaned copy that retains missing model inputs and unusual basket values.

    Raises:
        AssertionError: A cleaned-data invariant fails.
    """
    rows = [audit_row("Raw input", df)]

    cleaned = df.drop_duplicates(keep="first").copy()
    rows.append(audit_row("1. Remove exact duplicates", cleaned))

    for column in cleaned.select_dtypes(include=["object", "string"]):
        cleaned[column] = cleaned[column].astype("string").str.strip()
    cleaned["city"] = cleaned["city"].str.title().replace("Bangalore", "Bengaluru")
    cleaned["weather"] = cleaned["weather"].mask(cleaned["weather"].eq("NA"))
    rows.append(audit_row("2. Standardize strings", cleaned))

    cleaned["order_value_inr"] = (
        cleaned["order_value_inr"]
        .astype("string")
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .astype("float64")
    )
    cleaned["order_ts"] = parse_order_timestamps(cleaned["order_ts"])
    rows.append(audit_row("3. Correct data types", cleaned))

    # Keep unknown distances so downstream pipelines can fit their own imputers.
    impossible = cleaned["items"].eq(0) | cleaned["distance_km"].lt(0)
    cleaned = cleaned.loc[~impossible.fillna(False)].copy()
    rows.append(audit_row("4. Remove impossible values", cleaned))

    assert not cleaned.duplicated().any(), "Cleaned orders contain duplicate rows"
    assert set(cleaned["city"].unique()) == set(CITIES), "Unexpected cleaned city values"
    assert cleaned["items"].ge(1).fillna(False).all(), "Items must be at least 1"
    assert cleaned["distance_km"].dropna().gt(0).all(), "Known distances must be positive"
    assert cleaned["order_ts"].notna().all(), "Some order timestamps did not parse"
    assert cleaned["order_ts"].between(ORDER_START, ORDER_END).all(), "Timestamp out of range"
    assert is_numeric_dtype(cleaned["order_value_inr"]), "Order value must be numeric"

    AUDIT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_REPORT.write_text(
        "\n".join(
            [
                "# Part A data audit",
                "",
                "## Cleaning and split audit",
                "",
                "Missing cells are counted across `distance_km`, `prep_time_min`, "
                "`rider_load` and `weather`.",
                "",
                "| Step | Rows | Missing cells |",
                "| --- | ---: | ---: |",
                *rows,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return cleaned


def flag_outliers(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag basket values outside training IQR fences in copies of both splits.

    Args:
        train (pd.DataFrame): Training orders used to calculate the fences.
        test (pd.DataFrame): Held-out orders evaluated against those fences.
    """
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train_flags = train["order_value_inr"].lt(lower) | train["order_value_inr"].gt(upper)
    test_flags = test["order_value_inr"].lt(lower) | test["order_value_inr"].gt(upper)
    return (
        train.assign(is_value_outlier=train_flags.astype(int)),
        test.assign(is_value_outlier=test_flags.astype(int)),
    )


def impute_train_test(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fill each split with training medians and the training weather mode.

    Raises:
        AssertionError: Either returned split still contains missing values.

    Args:
        train (pd.DataFrame): Training orders used to learn replacement values.
        test (pd.DataFrame): Held-out orders filled with the training values.
    """
    fills = train[list(NUMERIC_IMPUTATION_COLUMNS)].median().to_dict()
    fills["weather"] = train["weather"].mode().iat[0]
    train_imputed = train.fillna(fills)
    test_imputed = test.fillna(fills)
    assert not train_imputed.isna().any().any(), "Imputed training set contains missing values"
    assert not test_imputed.isna().any().any(), "Imputed test set contains missing values"
    return train_imputed, test_imputed


if __name__ == "__main__":
    clean_orders(load_orders())
