"""Generate the Part A splits and audit with python -m scripts.partA_clean_and_audit."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

# Direct execution starts with scripts/ on the import path.
if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cleaning import (  # noqa: E402
    AUDIT_REPORT,
    CITIES,
    DATA_DIRECTORY,
    MISSING_COLUMNS,
    ORDER_END,
    ORDER_START,
    audit_row,
    clean_orders,
    flag_outliers,
    impute_train_test,
    load_orders,
    parse_order_timestamps,
)

SEED = 42
ALPHA = 0.05
WEATHER = ("clear", "rain", "heavy_rain")


def summarize_orders(train: pd.DataFrame) -> str:
    """Join reference tables and cross-check city and weather aggregates with NumPy.

    Args:
        train (pd.DataFrame): Imputed training orders with keys for both reference tables.
    """
    restaurants = pd.read_csv(DATA_DIRECTORY / "restaurants.csv")
    customers = pd.read_csv(DATA_DIRECTORY / "customers.csv").drop(columns="city")
    merged = train.merge(
        restaurants,
        on="restaurant_id",
        how="left",
        indicator="_merge_restaurant",
        validate="many_to_one",
    ).merge(
        customers,
        on="customer_id",
        how="left",
        indicator="_merge_customer",
        validate="many_to_one",
    )
    assert not merged["_merge_restaurant"].eq("left_only").any(), "Unmatched restaurant"
    assert not merged["_merge_customer"].eq("left_only").any(), "Unmatched customer"

    by_city_weather = merged.groupby(["city", "weather"]).agg(
        mean_delivery_min=("delivery_time_min", "mean"),
        order_count=("order_id", "size"),
        cancellation_rate=("cancelled", "mean"),
    )
    over_60 = (
        merged.assign(over_60=merged["delivery_time_min"].gt(60))
        .groupby("city")["over_60"]
        .mean()
        .mul(100)
        .rename("orders_over_60_pct")
    )
    pandas_means = by_city_weather["mean_delivery_min"].unstack("weather")
    pandas_means = pandas_means.reindex(index=list(CITIES), columns=list(WEATHER))

    delivery = train["delivery_time_min"].to_numpy()
    city_mask = train["city"].to_numpy()[:, None] == np.array(CITIES)
    weather_mask = train["weather"].to_numpy()[:, None] == np.array(WEATHER)
    numpy_over_60 = 100 * (city_mask & (delivery[:, None] > 60)).sum(axis=0) / city_mask.sum(axis=0)
    # Broadcast order membership across all city and weather combinations.
    group_mask = city_mask[:, :, None] & weather_mask[:, None, :]
    numpy_means = (delivery[:, None, None] * group_mask).sum(axis=0) / group_mask.sum(axis=0)
    np.testing.assert_allclose(numpy_over_60, over_60.reindex(CITIES), atol=1e-6, rtol=0)
    np.testing.assert_allclose(numpy_means, pandas_means.to_numpy(), atol=1e-6, rtol=0)
    max_difference = max(
        np.max(abs(numpy_over_60 - over_60.reindex(CITIES).to_numpy())),
        np.max(abs(numpy_means - pandas_means.to_numpy())),
    )
    print(f"Largest NumPy–pandas difference: {max_difference:.3g}")
    city_summary = over_60.reindex(CITIES).to_frame()
    city_summary["orders_over_60_pct_numpy"] = numpy_over_60
    city_summary["mean_delivery_min"] = merged.groupby("city")["delivery_time_min"].mean()

    return "\n\n".join(
        [
            "## Imputed training orders by city and weather",
            f"All {len(merged):,} orders matched both reference tables. "
            "Cancellation rate is the fraction of orders cancelled.",
            by_city_weather.reset_index().to_markdown(index=False, floatfmt=".4f"),
            "### Delivery times by city",
            city_summary.to_markdown(floatfmt=".4f"),
            "### NumPy mean delivery times in minutes",
            pd.DataFrame(numpy_means, index=CITIES, columns=WEATHER).to_markdown(floatfmt=".4f"),
            "The NumPy city percentages and city-by-weather means both agreed with pandas "
            f"within an absolute tolerance of 1e-6. The maximum difference was {max_difference:.3g}.",
        ]
    )


def exploratory_analysis(raw: pd.DataFrame, train: pd.DataFrame) -> str:
    """Describe source defects and report training-only skewness and correlations.

    Args:
        raw (pd.DataFrame): Source orders before cleaning.
        train (pd.DataFrame): Imputed training orders for skewness and correlation estimates.
    """
    columns = ["delivery_time_min", "order_value_inr"]
    skewness = pd.DataFrame(
        {"Original skewness": train[columns].skew(), "Log skewness": np.log(train[columns]).skew()}
    )
    features = train.select_dtypes(include="number").drop(
        columns=["order_id", "customer_id", "restaurant_id", "delivery_time_min"]
    )
    correlations = features.corrwith(train["delivery_time_min"])
    strongest = correlations.loc[correlations.abs().nlargest(3).index]

    unique = raw.drop_duplicates()
    zero_items = unique["items"].eq(0)
    negative_distance = unique["distance_km"].lt(0)
    text_weather = unique["weather"].str.strip().eq("NA")
    blank_cells = unique[list(MISSING_COLUMNS)].isna()
    city = unique["city"].str.strip().str.title().replace("Bangalore", "Bengaluru")
    city_variants = unique["city"].ne(city)
    day_first = unique["order_ts"].str.contains("/", regex=False)
    currency_text = unique["order_value_inr"].str.startswith("INR")
    timestamps = parse_order_timestamps(unique["order_ts"])
    outside_window = timestamps.notna() & ~timestamps.between(ORDER_START, ORDER_END)
    future = timestamps.gt(pd.Timestamp.now())
    unparsed = timestamps.isna()
    quality = pd.DataFrame(
        [
            (
                "Accuracy",
                f"{zero_items.sum():,} zero item counts and {negative_distance.sum():,} "
                "negative distances",
                (zero_items | negative_distance).sum(),
                "Step 4 removed the affected orders.",
            ),
            (
                "Completeness",
                f"{blank_cells.sum().sum():,} blank cells and {text_weather.sum():,} "
                "weather values encoded as `NA`",
                (blank_cells.any(axis=1) | text_weather).sum(),
                "Step 2 converted `NA` to missing. Task 4 imputed missing values after splitting.",
            ),
            (
                "Consistency",
                f"{day_first.sum():,} day-first timestamps alongside year-first timestamps, "
                f"{city_variants.sum():,} city variants and {currency_text.sum():,} "
                "currency-formatted values",
                (day_first | city_variants | currency_text).sum(),
                "Step 2 standardized cities. Step 3 parsed the timestamps and currency values.",
            ),
            (
                "Timeliness",
                f"{outside_window.sum():,} timestamps outside the stated window, "
                f"{future.sum():,} in the future and {unparsed.sum():,} unparsed",
                (outside_window | future | unparsed).sum(),
                "Step 3 parsed the timestamps for the window and future checks.",
            ),
        ],
        columns=["Dimension", "Observed defect", "Affected rows", "Handling"],
    )
    return "\n\n".join(
        [
            "## Exploratory analysis",
            "Skewness and Pearson correlations use imputed training orders. "
            "Skewness uses the natural log, and correlations are ranked by absolute value "
            "with identifiers and the target excluded.",
            skewness.to_markdown(floatfmt=".4f"),
            strongest.to_frame("Pearson correlation with delivery time").to_markdown(
                floatfmt=".4f"
            ),
            "### Data quality",
            "Defect counts describe the raw orders after exact deduplication. Each affected order "
            "is counted once per dimension, even when it has several defects.",
            quality.to_markdown(index=False),
        ]
    )


def hypothesis_tests(train: pd.DataFrame) -> str:
    """Select tests based on normality checks and report training-set inferences.

    Args:
        train (pd.DataFrame): Imputed training orders used for statistical tests.
    """
    deliveries = train.groupby("weather")["delivery_time_min"]
    clear = deliveries.get_group("clear").sample(n=500, random_state=SEED)
    rain = deliveries.get_group("rain").sample(n=500, random_state=SEED)
    clear_shapiro, rain_shapiro = stats.shapiro(clear), stats.shapiro(rain)
    both_normal = clear_shapiro.pvalue >= ALPHA and rain_shapiro.pvalue >= ALPHA
    results = [
        (
            f"Shapiro–Wilk ({weather})",
            "Delivery times follow a normal distribution.",
            "Delivery times deviate from a normal distribution.",
            f"W = {result.statistic:.5f}",
            result.pvalue,
            f"The {weather} sample shows evidence against normality."
            if result.pvalue < ALPHA
            else f"The {weather} sample provides insufficient evidence against normality.",
        )
        for weather, result in [("clear", clear_shapiro), ("rain", rain_shapiro)]
    ]

    city_deliveries = [group.to_numpy() for _, group in train.groupby("city")["delivery_time_min"]]
    if both_normal:
        weather_result = stats.ttest_ind(clear, rain, equal_var=False)
        weather_test = "Welch two-sample t-test"
        weather_null = "Mean delivery time is the same in clear weather and rain."
        weather_alternative = "Mean delivery times differ between clear weather and rain."
        weather_stat = "t"
        city_result = stats.f_oneway(*city_deliveries)
        city_test, city_stat = "One-way ANOVA (cities)", "F"
        city_null = "All five cities have the same mean delivery time."
        city_alternative = "At least one city has a different mean delivery time."
        choice = "Both weather samples pass the normality screen, so Welch's t-test compares "
        choice += "their means and one-way ANOVA compares city means."
    else:
        weather_result = stats.mannwhitneyu(clear, rain, alternative="two-sided")
        weather_test = "Mann–Whitney U (clear vs rain)"
        weather_null = "Delivery-time distributions are the same in clear weather and rain."
        weather_alternative = "Delivery-time distributions differ between clear weather and rain."
        weather_stat = "U"
        city_result = stats.kruskal(*city_deliveries)
        city_test, city_stat = "Kruskal–Wallis (cities)", "H"
        city_null = "All five cities have the same delivery-time distribution."
        city_alternative = "At least one city has a different delivery-time distribution."
        choice = (
            "At least one weather sample shows evidence against normality. "
            "Following the assignment's normality rule, the weather and city comparisons use ranks. "
            "The normality screen covered weather groups."
        )
    results.extend(
        [
            (
                weather_test,
                weather_null,
                weather_alternative,
                f"{weather_stat} = {weather_result.statistic:.5f}",
                weather_result.pvalue,
                "Delivery times differ between clear and rainy conditions."
                if weather_result.pvalue < ALPHA
                else "The samples provide insufficient evidence of a delivery-time difference by weather.",
            ),
            (
                city_test,
                city_null,
                city_alternative,
                f"{city_stat} = {city_result.statistic:.5f}",
                city_result.pvalue,
                "Delivery performance differs in at least one city."
                if city_result.pvalue < ALPHA
                else "Training orders provide insufficient evidence of a city-level delivery-time difference.",
            ),
        ]
    )
    observed = pd.crosstab(train["payment_mode"], train["cancelled"])
    chi = stats.chi2_contingency(observed)
    expected = pd.DataFrame(chi.expected_freq, index=observed.index, columns=observed.columns)
    results.append(
        (
            "Chi-square test of independence",
            "Payment mode and cancellation are independent.",
            "Payment mode and cancellation are associated.",
            f"χ²({chi.dof}) = {chi.statistic:.5f}",
            chi.pvalue,
            "Cancellation rates vary by payment mode."
            if chi.pvalue < ALPHA
            else "Training orders provide insufficient evidence that cancellation varies by payment mode.",
        )
    )
    tests = pd.DataFrame(
        results, columns=["Test", "H0", "H1", "Statistic", "p-value", "Decision"]
    ).assign(alpha=ALPHA)
    tests = tests[["Test", "H0", "H1", "Statistic", "p-value", "alpha", "Decision"]]

    delivery = train["delivery_time_min"]
    n, mean, sd = len(delivery), delivery.mean(), delivery.std(ddof=1)
    margin = 1.96 * sd / np.sqrt(n)
    interval = pd.DataFrame(
        [[n, mean, sd, mean - margin, mean + margin]],
        columns=["n", "Mean (min)", "Sample SD (min)", "95% lower (min)", "95% upper (min)"],
    )
    return "\n\n".join(
        [
            "## Hypothesis tests and confidence interval",
            "The normality and two-sample tests use 500 randomly selected training orders from each "
            f"weather group (seed {SEED}). The sample means are {clear.mean():.2f} minutes for clear "
            f"weather and {rain.mean():.2f} minutes for rain. {choice} "
            "The city and payment tests and the confidence interval use the full imputed training set.",
            tests.to_markdown(index=False, floatfmt=("", "", "", "", ".4g", ".2f", "")),
            "### Cancellation counts by payment mode",
            "Observed frequencies (0 = uncancelled, 1 = cancelled)",
            observed.to_markdown(),
            "Expected frequencies under independence",
            expected.to_markdown(floatfmt=".2f"),
            "Other factors associated with both payment choice and cancellation could explain "
            "the observed association, so the test cannot establish causation.",
            "### Mean delivery time",
            interval.to_markdown(index=False, floatfmt=(",.0f", ".3f", ".3f", ".3f", ".3f")),
            "Over repeated sampling, about 95% of intervals constructed as the sample mean "
            "± 1.96 times the sample standard deviation divided by the square root of the sample "
            "size would contain the population mean delivery time.",
            "A Type I error would be concluding that clear and rainy delivery times differ when "
            "the weather comparison's null hypothesis is true.",
            "A Type II error would be failing to detect a difference in clear and rainy delivery "
            "times when the weather comparison's null hypothesis is false.",
        ]
    )


def main() -> None:
    """Clean the source orders, export both stratified splits and write the audit."""
    raw = load_orders()
    cleaned = clean_orders(raw)
    train, test = train_test_split(
        cleaned, test_size=0.2, random_state=SEED, stratify=cleaned["cancelled"]
    )
    train, test = flag_outliers(train, test)
    train_imputed, test_imputed = impute_train_test(train, test)
    train.to_csv(DATA_DIRECTORY / "train.csv", index=False, lineterminator="\n")
    test.to_csv(DATA_DIRECTORY / "test.csv", index=False)
    train_imputed.to_csv(DATA_DIRECTORY / "train_imputed.csv", index=False)
    test_imputed.to_csv(DATA_DIRECTORY / "test_imputed.csv", index=False)

    train_imputed = pd.read_csv(DATA_DIRECTORY / "train_imputed.csv")
    flag_notes = (
        f"The stratified 80/20 split used seed {SEED}. The training IQR fences flagged "
        f"**{train['is_value_outlier'].sum():,} training orders** and "
        f"**{test['is_value_outlier'].sum():,} test orders**. All flagged orders were retained. "
        "The training medians and weather mode were applied to both imputed splits."
    )
    sections = [
        "\n".join(
            [
                audit_row("Flag outliers (train)", train),
                audit_row("Flag outliers (test)", test),
                audit_row("Impute missing values (train)", train_imputed),
                audit_row("Impute missing values (test)", test_imputed),
            ]
        ),
        flag_notes,
        summarize_orders(train_imputed),
        exploratory_analysis(raw, train_imputed),
        hypothesis_tests(train_imputed),
    ]
    with AUDIT_REPORT.open("a", encoding="utf-8") as report:
        report.write("\n\n".join(sections) + "\n")
    print(f"Cleaned {len(cleaned):,} rows. Wrote {len(train):,} train and {len(test):,} test rows.")
    print(f"Audit report: {AUDIT_REPORT}")


if __name__ == "__main__":
    main()
