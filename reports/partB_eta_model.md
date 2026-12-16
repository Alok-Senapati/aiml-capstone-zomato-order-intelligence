# Delivery-time estimate

Predict the continuous delivery time in minutes using order-time inputs. The training-mean baseline had test RMSE 14.750 minutes. The goal was a 30% reduction. Lasso reached 4.915 minutes, a 66.7% reduction.

## Feature availability

| Column | Decision at order time |
|---|---|
| order_id | Exclude the transaction identifier. |
| customer_id | Exclude the customer identifier and avoid memorising repeat customers. |
| delivery_time_min | Exclude the realised duration, which is the ETA target. |
| cancelled | Exclude the eventual outcome, which is the cancellation target. |
| refund_issued | Exclude the refund outcome, which is recorded after the order. |
| is_value_outlier | Exclude the audit flag and use the basket value directly. |
| prep_time_min | Keep as the kitchen's current preparation estimate. |
| rider_load | Keep as the order-time dispatch queue snapshot. |

Restaurant counts use the full training split and no target. Each fold fits its own imputer, scaler and encoder. The linear design includes an intercept.

Design rank 31/31. Baseline categories in encoder order are Bengaluru, clear, card, Biryani, long.

### Largest linear coefficients

| feature            |   minutes |
|:-------------------|----------:|
| weather_heavy_rain |  14.24451 |
| distance_km        |  11.07059 |
| weather_rain       |   6.09609 |

Numeric coefficients are minutes per training standard deviation. Each dummy's coefficient is the difference from its baseline category at fixed other inputs.

## Training comparisons

Five shuffled training folds rank hyperparameters. One fixed training-only validation split ranks the candidate configurations before the final refit. The random XGBoost search samples 20 configurations.

| run_id   | model      | params_json                                                                                                     |   cv_rmse_mean |   cv_rmse_std |   val_rmse |
|:---------|:-----------|:----------------------------------------------------------------------------------------------------------------|---------------:|--------------:|-----------:|
| ETA-001  | Linear     | {}                                                                                                              |        4.80632 |       0.13186 |    4.78713 |
| ETA-002  | KNN        | {"model__n_neighbors": 3}                                                                                       |        7.84606 |       0.18163 |    7.76326 |
| ETA-003  | KNN        | {"model__n_neighbors": 5}                                                                                       |        7.41801 |       0.18493 |    7.36507 |
| ETA-004  | KNN        | {"model__n_neighbors": 7}                                                                                       |        7.26608 |       0.16062 |    7.14313 |
| ETA-005  | KNN        | {"model__n_neighbors": 9}                                                                                       |        7.20034 |       0.16972 |    7.06093 |
| ETA-006  | KNN        | {"model__n_neighbors": 11}                                                                                      |        7.20130 |       0.17774 |    7.00271 |
| ETA-007  | KNN        | {"model__n_neighbors": 13}                                                                                      |        7.16814 |       0.18053 |    6.99480 |
| ETA-008  | KNN        | {"model__n_neighbors": 15}                                                                                      |        7.18215 |       0.18697 |    6.96714 |
| ETA-009  | KNN        | {"model__n_neighbors": 17}                                                                                      |        7.19023 |       0.19570 |    6.97102 |
| ETA-010  | KNN        | {"model__n_neighbors": 19}                                                                                      |        7.21467 |       0.20638 |    6.98682 |
| ETA-011  | KNN        | {"model__n_neighbors": 21}                                                                                      |        7.23018 |       0.20872 |    7.00333 |
| ETA-012  | KNN        | {"model__n_neighbors": 23}                                                                                      |        7.24345 |       0.19942 |    7.00284 |
| ETA-013  | KNN        | {"model__n_neighbors": 25}                                                                                      |        7.26373 |       0.19312 |    7.00349 |
| ETA-014  | KNN        | {"model__n_neighbors": 27}                                                                                      |        7.28809 |       0.19848 |    7.02063 |
| ETA-015  | KNN        | {"model__n_neighbors": 29}                                                                                      |        7.31108 |       0.19771 |    7.02945 |
| ETA-016  | KNN        | {"model__n_neighbors": 31}                                                                                      |        7.33700 |       0.19687 |    7.04425 |
| ETA-017  | Ridge      | {"model__alpha": 0.0001}                                                                                        |        4.80632 |       0.13186 |    4.78713 |
| ETA-018  | Ridge      | {"model__alpha": 0.0007196856730011522}                                                                         |        4.80632 |       0.13186 |    4.78713 |
| ETA-019  | Ridge      | {"model__alpha": 0.005179474679231213}                                                                          |        4.80632 |       0.13186 |    4.78713 |
| ETA-020  | Ridge      | {"model__alpha": 0.03727593720314938}                                                                           |        4.80632 |       0.13186 |    4.78711 |
| ETA-021  | Ridge      | {"model__alpha": 0.2682695795279725}                                                                            |        4.80630 |       0.13191 |    4.78702 |
| ETA-022  | Ridge      | {"model__alpha": 1.9306977288832496}                                                                            |        4.80628 |       0.13223 |    4.78638 |
| ETA-023  | Ridge      | {"model__alpha": 13.89495494373136}                                                                             |        4.80947 |       0.13426 |    4.78416 |
| ETA-024  | Ridge      | {"model__alpha": 100.0}                                                                                         |        4.90363 |       0.14232 |    4.83014 |
| ETA-025  | Lasso      | {"model__alpha": 0.0001}                                                                                        |        4.80627 |       0.13183 |    4.78700 |
| ETA-026  | Lasso      | {"model__alpha": 0.0007196856730011522}                                                                         |        4.80592 |       0.13168 |    4.78623 |
| ETA-027  | Lasso      | {"model__alpha": 0.005179474679231213}                                                                          |        4.80397 |       0.13119 |    4.78202 |
| ETA-028  | Lasso      | {"model__alpha": 0.03727593720314938}                                                                           |        4.80888 |       0.13114 |    4.77614 |
| ETA-029  | Lasso      | {"model__alpha": 0.2682695795279725}                                                                            |        5.16960 |       0.13384 |    5.10190 |
| ETA-030  | Lasso      | {"model__alpha": 1.9306977288832496}                                                                            |        6.95562 |       0.18281 |    6.96834 |
| ETA-031  | Lasso      | {"model__alpha": 13.89495494373136}                                                                             |       14.61919 |       0.17342 |   14.30930 |
| ETA-032  | Lasso      | {"model__alpha": 100.0}                                                                                         |       14.61919 |       0.17342 |   14.30930 |
| ETA-033  | ElasticNet | {"model__alpha": 0.0001}                                                                                        |        4.80628 |       0.13190 |    4.78691 |
| ETA-034  | ElasticNet | {"model__alpha": 0.0007196856730011522}                                                                         |        4.80610 |       0.13220 |    4.78567 |
| ETA-035  | ElasticNet | {"model__alpha": 0.005179474679231213}                                                                          |        4.80997 |       0.13416 |    4.78273 |
| ETA-036  | ElasticNet | {"model__alpha": 0.03727593720314938}                                                                           |        4.93564 |       0.14270 |    4.87623 |
| ETA-037  | ElasticNet | {"model__alpha": 0.2682695795279725}                                                                            |        5.61230 |       0.17713 |    5.49452 |
| ETA-038  | ElasticNet | {"model__alpha": 1.9306977288832496}                                                                            |        8.80771 |       0.20310 |    8.60509 |
| ETA-039  | ElasticNet | {"model__alpha": 13.89495494373136}                                                                             |       14.17785 |       0.17743 |   13.89824 |
| ETA-040  | ElasticNet | {"model__alpha": 100.0}                                                                                         |       14.61919 |       0.17342 |   14.30930 |
| ETA-041  | Forest     | {}                                                                                                              |        5.40763 |       0.11268 |    5.29070 |
| ETA-042  | XGBoost    | {"model__n_estimators": 200, "model__min_child_weight": 5, "model__max_depth": 2, "model__learning_rate": 0.03} |        5.60017 |       0.12977 |    5.45862 |
| ETA-043  | XGBoost    | {"model__n_estimators": 300, "model__min_child_weight": 1, "model__max_depth": 4, "model__learning_rate": 0.12} |        5.03904 |       0.09532 |    5.08230 |
| ETA-044  | XGBoost    | {"model__n_estimators": 100, "model__min_child_weight": 1, "model__max_depth": 5, "model__learning_rate": 0.03} |        5.36809 |       0.13448 |    5.26195 |
| ETA-045  | XGBoost    | {"model__n_estimators": 100, "model__min_child_weight": 1, "model__max_depth": 2, "model__learning_rate": 0.03} |        7.07449 |       0.13174 |    6.87483 |
| ETA-046  | XGBoost    | {"model__n_estimators": 200, "model__min_child_weight": 5, "model__max_depth": 2, "model__learning_rate": 0.06} |        4.96882 |       0.13145 |    4.92237 |
| ETA-047  | XGBoost    | {"model__n_estimators": 300, "model__min_child_weight": 1, "model__max_depth": 2, "model__learning_rate": 0.12} |        4.90132 |       0.12417 |    4.89303 |
| ETA-048  | XGBoost    | {"model__n_estimators": 200, "model__min_child_weight": 5, "model__max_depth": 3, "model__learning_rate": 0.03} |        5.12914 |       0.11527 |    5.05462 |
| ETA-049  | XGBoost    | {"model__n_estimators": 200, "model__min_child_weight": 5, "model__max_depth": 3, "model__learning_rate": 0.06} |        4.93100 |       0.11148 |    4.90326 |
| ETA-050  | XGBoost    | {"model__n_estimators": 100, "model__min_child_weight": 1, "model__max_depth": 4, "model__learning_rate": 0.03} |        5.60030 |       0.12102 |    5.49841 |
| ETA-051  | XGBoost    | {"model__n_estimators": 100, "model__min_child_weight": 1, "model__max_depth": 3, "model__learning_rate": 0.12} |        4.92930 |       0.10986 |    4.89641 |
| ETA-052  | XGBoost    | {"model__n_estimators": 300, "model__min_child_weight": 5, "model__max_depth": 5, "model__learning_rate": 0.06} |        5.04404 |       0.11318 |    5.04221 |
| ETA-053  | XGBoost    | {"model__n_estimators": 200, "model__min_child_weight": 1, "model__max_depth": 3, "model__learning_rate": 0.06} |        4.93278 |       0.10978 |    4.89486 |
| ETA-054  | XGBoost    | {"model__n_estimators": 100, "model__min_child_weight": 5, "model__max_depth": 3, "model__learning_rate": 0.03} |        6.12354 |       0.12707 |    5.97001 |
| ETA-055  | XGBoost    | {"model__n_estimators": 100, "model__min_child_weight": 5, "model__max_depth": 5, "model__learning_rate": 0.06} |        5.02703 |       0.11697 |    4.98138 |
| ETA-056  | XGBoost    | {"model__n_estimators": 300, "model__min_child_weight": 5, "model__max_depth": 2, "model__learning_rate": 0.03} |        5.12933 |       0.13253 |    5.04372 |
| ETA-057  | XGBoost    | {"model__n_estimators": 200, "model__min_child_weight": 5, "model__max_depth": 5, "model__learning_rate": 0.03} |        5.01049 |       0.11477 |    4.97904 |
| ETA-058  | XGBoost    | {"model__n_estimators": 300, "model__min_child_weight": 1, "model__max_depth": 3, "model__learning_rate": 0.12} |        4.94047 |       0.09894 |    4.94363 |
| ETA-059  | XGBoost    | {"model__n_estimators": 200, "model__min_child_weight": 1, "model__max_depth": 2, "model__learning_rate": 0.12} |        4.90709 |       0.13123 |    4.88449 |
| ETA-060  | XGBoost    | {"model__n_estimators": 100, "model__min_child_weight": 5, "model__max_depth": 3, "model__learning_rate": 0.06} |        5.12278 |       0.11646 |    5.04106 |
| ETA-061  | XGBoost    | {"model__n_estimators": 100, "model__min_child_weight": 5, "model__max_depth": 4, "model__learning_rate": 0.06} |        5.00123 |       0.12494 |    4.96422 |
| FINAL    | Lasso      | {"model__alpha": 0.03727593720314938}                                                                           |        4.80888 |       0.13114 |    4.77614 |

Lasso set 3 coefficients to zero: rain_distance, city_Mumbai, cuisine_Pizza. Its L1 penalty has a corner at zero; Ridge's smooth L2 penalty shrinks continuously.

Forest R² was 0.8661 out of bag, 0.8633 on validation, and 0.8623 on test. XGBoost early stopping selected iteration 158 (zero-based), with validation RMSE 4.880.

### Forest impurity importance

| feature       |   importance |
|:--------------|-------------:|
| distance_km   |      0.67269 |
| prep_time_min |      0.14947 |
| rain_distance |      0.05860 |
| rider_load    |      0.02549 |
| peak          |      0.02334 |

### Forest permutation importance

| feature       |   importance |
|:--------------|-------------:|
| distance_km   |     10.22984 |
| prep_time_min |      3.31997 |
| rain_distance |      1.50607 |
| peak          |      0.73492 |
| rider_load    |      0.69429 |

Impurity measures the splits chosen by the model. Permutation measures the loss of predictive accuracy after shuffling a column and can redistribute credit among correlated features.

## Held-out errors

On the training-only validation split, 96.7% of ETA predictions were within 10 minutes. The service logs that aggregate rate with ETA predictions.

Residual mean -0.051 minutes and standard deviation 4.916. MAE is 3.527 minutes. RMSE emphasises large misses.

| city      |   orders |    RMSE |   residual_SD |
|:----------|---------:|--------:|--------------:|
| Bengaluru |      518 | 4.63276 |       4.63701 |
| Delhi     |      450 | 4.72495 |       4.73009 |
| Hyderabad |      426 | 4.91968 |       4.92542 |
| Mumbai    |      525 | 4.81511 |       4.81966 |
| Pune      |      473 | 5.46728 |       5.45994 |

Short is up to 3 km, medium is above 3 through 7 km, and long is above 7 km.

| Distance band    |   orders |     RMSE |   residual_SD |
|:-----------------|---------:|---------:|--------------:|
| Distance missing |       91 | 13.75507 |      13.79028 |
| Long             |      330 |  5.58048 |       5.57906 |
| Medium           |     1021 |  4.18807 |       4.18377 |
| Short            |      950 |  3.61034 |       3.61095 |

The residual spread widens with distance. Use a range informed by the distance band when presenting ETA. The largest band RMSE occurs in distance missing. Synthetic traffic and dispatch patterns limit what these figures say about live orders.

Pipeline SHA-256: `f1b87be1aef983b58478580987ad2da12becbcff218b1be4c19b91c353d724bf`. Size is 3,434 bytes. Load joblib artifacts only from a trusted source.
