# Customer intelligence

## Segmentation

|       K |       WCSS |    Dunn |
|--------:|-----------:|--------:|
| 2.00000 | 3587.04252 | 0.17405 |
| 3.00000 |  900.64265 | 0.33418 |
| 4.00000 |  811.79050 | 0.01084 |
| 5.00000 |  741.75133 | 0.01377 |
| 6.00000 |  702.14866 | 0.02817 |
| 7.00000 |  667.21308 | 0.02817 |

Three clusters capture the largest remaining drop after two and have the highest Dunn index. Dunn depends on the closest pair and the widest cluster, so a single boundary point can outweigh visible changes in within-cluster dispersion.

|   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share |   size | segment                   | action                            |
|-----------------:|----------------------:|--------------:|-------------------:|-------:|:--------------------------|:----------------------------------|
|          5.07598 |             647.26793 |       0.15012 |            0.40160 |    338 | Late-night premium buyers | Promote late-night inventory.     |
|          3.06304 |             280.61848 |       0.10084 |            0.05445 |    842 | Occasional buyers         | Offer a repeat-order reminder.    |
|          9.00789 |             421.31381 |       0.45079 |            0.09742 |    620 | Deal regulars             | Offer a targeted weekday voucher. |

|   component |   explained |
|------------:|------------:|
|     1.00000 |     0.53411 |
|     2.00000 |     0.40457 |
|     3.00000 |     0.03370 |
|     4.00000 |     0.02762 |

3 components retain 95% of variance.

| segment                   |      PC1 |      PC2 |
|:--------------------------|---------:|---------:|
| Late-night premium buyers |  1.43396 |  2.23046 |
| Occasional buyers         | -1.51058 |  0.03981 |
| Deal regulars             |  1.26972 | -1.27002 |

PCA preserves variance through linear combinations of the four inputs. A two-axis projection can hide differences on the remaining axes.

## Anomaly detection

| method                |   flagged |   true_positives |   precision |   recall |      F1 |
|:----------------------|----------:|-----------------:|------------:|---------:|--------:|
| Absolute z > 3        |       120 |              120 |     1.00000 |  1.00000 | 1.00000 |
| IQR                   |       156 |              120 |     0.76923 |  1.00000 | 0.86957 |
| Isolation forest 0.01 |       120 |              117 |     0.97500 |  0.97500 | 0.97500 |

| method                 |   flagged |   true_positives |   precision |   recall |      F1 |
|:-----------------------|----------:|-----------------:|------------:|---------:|--------:|
| Isolation forest 0.005 |        60 |               60 |     1.00000 |  0.50000 | 0.66667 |
| Isolation forest 0.01  |       120 |              117 |     0.97500 |  0.97500 | 0.97500 |
| Isolation forest 0.02  |       240 |              120 |     0.50000 |  1.00000 | 0.66667 |

I would deploy Absolute z > 3 for these synthetic baskets based on its F1 of 1.000. The Part A training value skew is 10.578. A long right tail makes standard deviations hard to interpret. If extremes become common enough, they raise the mean and spread and can mask anomalies. Here the injected values are rare and far above ordinary orders, as the z-score recall shows.

## Recommendations

Sparsity is 91.78%. The global mean has RMSE 1.1751 and item-based filtering has RMSE 1.0055. Even in this sparse panel, some restaurants have enough shared raters to capture taste preferences.

The estimator uses up to ten positively similar rated neighbours. Similarity ties use smaller restaurant IDs. Without neighbours it uses the user's mean, or the training global mean for an unseen user. The lists use a full refit and exclude all known ratings.

|    user |   restaurant |   rating |
|--------:|-------------:|---------:|
| 1.00000 |     71.00000 |  2.46908 |
| 1.00000 |     58.00000 |  2.34394 |
| 1.00000 |     56.00000 |  2.28861 |
| 1.00000 |     46.00000 |  2.28239 |
| 1.00000 |      6.00000 |  2.27868 |
| 2.00000 |     42.00000 |  4.78152 |
| 2.00000 |     68.00000 |  4.72365 |
| 2.00000 |     10.00000 |  4.69883 |
| 2.00000 |      8.00000 |  4.68010 |
| 2.00000 |     59.00000 |  4.64461 |
| 3.00000 |      1.00000 |  4.00000 |
| 3.00000 |     11.00000 |  4.00000 |
| 3.00000 |     12.00000 |  4.00000 |
| 3.00000 |     13.00000 |  4.00000 |
| 3.00000 |     14.00000 |  4.00000 |
