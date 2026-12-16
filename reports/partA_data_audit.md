# Part A data audit

## Cleaning and split audit

Missing cells are counted across `distance_km`, `prep_time_min`, `rider_load` and `weather`.

| Step | Rows | Missing cells |
| --- | ---: | ---: |
| Raw input | 12,400 | 1,245 |
| 1. Remove exact duplicates | 12,000 | 1,200 |
| 2. Standardize strings | 12,000 | 1,440 |
| 3. Correct data types | 12,000 | 1,440 |
| 4. Remove impossible values | 11,960 | 1,437 |
| Flag outliers (train) | 9,568 | 1,148 |
| Flag outliers (test) | 2,392 | 289 |
| Impute missing values (train) | 9,568 | 0 |
| Impute missing values (test) | 2,392 | 0 |

The stratified 80/20 split used seed 42. The training IQR fences flagged **124 training orders** and **30 test orders**. All flagged orders were retained. The training medians and weather mode were applied to both imputed splits.

## Imputed training orders by city and weather

All 9,568 orders matched both reference tables. Cancellation rate is the fraction of orders cancelled.

| city      | weather    |   mean_delivery_min |   order_count |   cancellation_rate |
|:----------|:-----------|--------------------:|--------------:|--------------------:|
| Bengaluru | clear      |             51.6830 |          1332 |              0.0593 |
| Bengaluru | heavy_rain |             65.6164 |           140 |              0.1643 |
| Bengaluru | rain       |             57.9879 |           420 |              0.0524 |
| Delhi     | clear      |             51.3877 |          1304 |              0.0521 |
| Delhi     | heavy_rain |             64.7141 |           149 |              0.1342 |
| Delhi     | rain       |             57.2132 |           409 |              0.0465 |
| Hyderabad | clear      |             51.4180 |          1249 |              0.0568 |
| Hyderabad | heavy_rain |             65.8387 |           119 |              0.1176 |
| Hyderabad | rain       |             56.6504 |           365 |              0.0630 |
| Mumbai    | clear      |             51.4955 |          1502 |              0.0732 |
| Mumbai    | heavy_rain |             64.6113 |           186 |              0.1344 |
| Mumbai    | rain       |             58.1499 |           431 |              0.0742 |
| Pune      | clear      |             51.6214 |          1372 |              0.0510 |
| Pune      | heavy_rain |             67.6938 |           162 |              0.1605 |
| Pune      | rain       |             57.2152 |           428 |              0.0561 |

### Delivery times by city

| city      |   orders_over_60_pct |   orders_over_60_pct_numpy |   mean_delivery_min |
|:----------|---------------------:|---------------------------:|--------------------:|
| Bengaluru |              30.2854 |                    30.2854 |             54.1136 |
| Delhi     |              30.7197 |                    30.7197 |             53.7337 |
| Hyderabad |              29.1979 |                    29.1979 |             53.5103 |
| Mumbai    |              30.1085 |                    30.1085 |             54.0002 |
| Pune      |              30.0204 |                    30.0204 |             54.1688 |

### NumPy mean delivery times in minutes

|           |   clear |    rain |   heavy_rain |
|:----------|--------:|--------:|-------------:|
| Bengaluru | 51.6830 | 57.9879 |      65.6164 |
| Delhi     | 51.3877 | 57.2132 |      64.7141 |
| Hyderabad | 51.4180 | 56.6504 |      65.8387 |
| Mumbai    | 51.4955 | 58.1499 |      64.6113 |
| Pune      | 51.6214 | 57.2152 |      67.6938 |

The NumPy city percentages and city-by-weather means both agreed with pandas within an absolute tolerance of 1e-6. The maximum difference was 1.07e-13.

## Exploratory analysis

Skewness and Pearson correlations use imputed training orders. Skewness uses the natural log, and correlations are ranked by absolute value with identifiers and the target excluded.

|                   |   Original skewness |   Log skewness |
|:------------------|--------------------:|---------------:|
| delivery_time_min |              0.7173 |        -0.0892 |
| order_value_inr   |             10.5778 |         0.6672 |

|               |   Pearson correlation with delivery time |
|:--------------|-----------------------------------------:|
| distance_km   |                                   0.7820 |
| prep_time_min |                                   0.3703 |
| rider_load    |                                   0.1915 |

### Data quality

Defect counts describe the raw orders after exact deduplication. Each affected order is counted once per dimension, even when it has several defects.

| Dimension    | Observed defect                                                                                                     |   Affected rows | Handling                                                                         |
|:-------------|:--------------------------------------------------------------------------------------------------------------------|----------------:|:---------------------------------------------------------------------------------|
| Accuracy     | 25 zero item counts and 15 negative distances                                                                       |              40 | Step 4 removed the affected orders.                                              |
| Completeness | 1,200 blank cells and 240 weather values encoded as `NA`                                                            |            1382 | Step 2 converted `NA` to missing. Task 4 imputed missing values after splitting. |
| Consistency  | 2,400 day-first timestamps alongside year-first timestamps, 1,438 city variants and 1,200 currency-formatted values |            4408 | Step 2 standardized cities. Step 3 parsed the timestamps and currency values.    |
| Timeliness   | 0 timestamps outside the stated window, 0 in the future and 0 unparsed                                              |               0 | Step 3 parsed the timestamps for the window and future checks.                   |

## Hypothesis tests and confidence interval

The normality and two-sample tests use 500 randomly selected training orders from each weather group (seed 42). The sample means are 51.50 minutes for clear weather and 58.28 minutes for rain. At least one weather sample shows evidence against normality. Following the assignment's normality rule, the weather and city comparisons use ranks. The normality screen covered weather groups. The city and payment tests and the confidence interval use the full imputed training set.

| Test                            | H0                                                                  | H1                                                                 | Statistic         |   p-value |   alpha | Decision                                                                                |
|:--------------------------------|:--------------------------------------------------------------------|:-------------------------------------------------------------------|:------------------|----------:|--------:|:----------------------------------------------------------------------------------------|
| Shapiro–Wilk (clear)            | Delivery times follow a normal distribution.                        | Delivery times deviate from a normal distribution.                 | W = 0.96582       | 2.175e-09 |    0.05 | The clear sample shows evidence against normality.                                      |
| Shapiro–Wilk (rain)             | Delivery times follow a normal distribution.                        | Delivery times deviate from a normal distribution.                 | W = 0.98234       | 9.232e-06 |    0.05 | The rain sample shows evidence against normality.                                       |
| Mann–Whitney U (clear vs rain)  | Delivery-time distributions are the same in clear weather and rain. | Delivery-time distributions differ between clear weather and rain. | U = 89128.50000   | 3.996e-15 |    0.05 | Delivery times differ between clear and rainy conditions.                               |
| Kruskal–Wallis (cities)         | All five cities have the same delivery-time distribution.           | At least one city has a different delivery-time distribution.      | H = 2.99359       | 0.5589    |    0.05 | Training orders provide insufficient evidence of a city-level delivery-time difference. |
| Chi-square test of independence | Payment mode and cancellation are independent.                      | Payment mode and cancellation are associated.                      | χ²(3) = 182.22491 | 2.917e-39 |    0.05 | Cancellation rates vary by payment mode.                                                |

### Cancellation counts by payment mode

Observed frequencies (0 = uncancelled, 1 = cancelled)

| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

Expected frequencies under independence

| payment_mode   |       0 |      1 |
|:---------------|--------:|-------:|
| card           | 1810.27 | 126.73 |
| cod            | 1701.86 | 119.14 |
| upi            | 4577.54 | 320.46 |
| wallet         |  852.33 |  59.67 |

Other factors associated with both payment choice and cancellation could explain the observed association, so the test cannot establish causation.

### Mean delivery time

|     n |   Mean (min) |   Sample SD (min) |   95% lower (min) |   95% upper (min) |
|------:|-------------:|------------------:|------------------:|------------------:|
| 9,568 |       53.917 |            14.557 |            53.625 |            54.208 |

Over repeated sampling, about 95% of intervals constructed as the sample mean ± 1.96 times the sample standard deviation divided by the square root of the sample size would contain the population mean delivery time.

A Type I error would be concluding that clear and rainy delivery times differ when the weather comparison's null hypothesis is true.

A Type II error would be failing to detect a difference in clear and rainy delivery times when the weather comparison's null hypothesis is false.
