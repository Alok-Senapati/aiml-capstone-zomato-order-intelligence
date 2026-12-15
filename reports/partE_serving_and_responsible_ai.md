# Serving and responsible AI

## Drift against training

| feature         |   bins |        KS |         p |     PSI | status   |
|:----------------|-------:|----------:|----------:|--------:|:---------|
| items           |      6 |   0.00805 |   0.99962 | 0.00074 | no drift |
| order_value_inr |     10 |   0.01327 |   0.88611 | 0.00168 | no drift |
| distance_km     |     10 |   0.01418 |   0.84707 | 0.00309 | no drift |
| prep_time_min   |     10 |   0.01436 |   0.83238 | 0.00297 | no drift |
| rider_load      |      5 |   0.00477 |   1.00000 | 0.00090 | no drift |
| promo_used      |      1 |   0.00805 |   0.99962 | 0.00000 | no drift |
| weather         |      4 | nan       | nan       | 0.00068 | no drift |

## Drift after simulation

| feature         |   bins |        KS |         p |     PSI | status            |
|:----------------|-------:|----------:|----------:|--------:|:------------------|
| items           |      6 |   0.00805 |   0.99962 | 0.00074 | no drift          |
| order_value_inr |     10 |   0.01327 |   0.88611 | 0.00168 | no drift          |
| distance_km     |     10 |   0.61784 |   0.00000 | 4.89453 | significant drift |
| prep_time_min   |     10 |   0.01436 |   0.83238 | 0.00297 | no drift          |
| rider_load      |      5 |   0.00477 |   1.00000 | 0.00090 | no drift          |
| promo_used      |      1 |   0.00805 |   0.99962 | 0.00000 | no drift          |
| weather         |      4 | nan       | nan       | 0.23256 | significant drift |

Monitor inputs with PSI at least 0.10 and verify upstream collection when PSI exceeds 0.20. If significant drift persists over two windows and labelled performance falls below a gate, investigate and retrain on a representative sample.

## Fairness at the operating threshold

| city      |   orders |   positives |   selection_rate |   true_positive_rate |   false_positive_rate |   precision |
|:----------|---------:|------------:|-----------------:|---------------------:|----------------------:|------------:|
| Bengaluru |      518 |          33 |          0.16795 |              0.45455 |               0.14845 |     0.17241 |
| Delhi     |      450 |          25 |          0.15333 |              0.60000 |               0.12706 |     0.21739 |
| Hyderabad |      426 |          29 |          0.17136 |              0.62069 |               0.13854 |     0.24658 |
| Mumbai    |      525 |          29 |          0.17905 |              0.65517 |               0.15121 |     0.20213 |
| Pune      |      473 |          41 |          0.16913 |              0.56098 |               0.13194 |     0.28750 |

Demographic parity difference 0.0257; equal-opportunity difference 0.2006; selection ratio 0.8564 (above the 0.80 alert level). Small positive counts make city recall sensitive to a few orders. Test post-hoc calibration with more data per city, accepting that changing the operating point could raise total cost.

## Privacy

| file              | field               | classification    |
|:------------------|:--------------------|:------------------|
| orders.csv        | order_id            | Direct identifier |
| orders.csv        | customer_id         | Direct identifier |
| orders.csv        | restaurant_id       | Direct identifier |
| orders.csv        | order_ts            | Quasi-identifier  |
| orders.csv        | city                | Quasi-identifier  |
| orders.csv        | order_value_inr     | Quasi-identifier  |
| orders.csv        | distance_km         | Quasi-identifier  |
| orders.csv        | items               | Non-identifying   |
| orders.csv        | prep_time_min       | Non-identifying   |
| orders.csv        | rider_load          | Non-identifying   |
| orders.csv        | weather             | Non-identifying   |
| orders.csv        | payment_mode        | Non-identifying   |
| orders.csv        | promo_used          | Non-identifying   |
| orders.csv        | delivery_time_min   | Non-identifying   |
| orders.csv        | cancelled           | Non-identifying   |
| orders.csv        | refund_issued       | Non-identifying   |
| restaurants.csv   | restaurant_id       | Direct identifier |
| restaurants.csv   | cuisine             | Quasi-identifier  |
| restaurants.csv   | rating              | Quasi-identifier  |
| restaurants.csv   | avg_prep_min        | Quasi-identifier  |
| restaurants.csv   | price_tier          | Quasi-identifier  |
| customers.csv     | customer_id         | Direct identifier |
| customers.csv     | city                | Quasi-identifier  |
| customers.csv     | monthly_orders      | Quasi-identifier  |
| customers.csv     | avg_order_value_inr | Quasi-identifier  |
| customers.csv     | promo_share         | Quasi-identifier  |
| customers.csv     | late_night_share    | Quasi-identifier  |
| anomaly_truth.csv | order_id            | Direct identifier |
| interactions.csv  | user_id             | Direct identifier |
| interactions.csv  | restaurant_id       | Direct identifier |
| interactions.csv  | rating              | Quasi-identifier  |
| tickets.csv       | ticket_id           | Direct identifier |
| tickets.csv       | text                | Quasi-identifier  |
| tickets.csv       | category            | Non-identifying   |
| help_center.json  | doc_id              | Non-identifying   |
| help_center.json  | text                | Non-identifying   |
| golden_set.json   | question            | Non-identifying   |
| golden_set.json   | expected_doc_id     | Non-identifying   |

The identifiers refer directly to records or entities inside this corpus. Real customer ticket text would require separate review because it can include contact details. Pseudonymisation substitutes an identifier with a token that can still be linked using additional information. Anonymisation removes or generalises identifying information so the person cannot reasonably be reidentified. Keep identifiers and request bodies out of prediction logs since reliability can be measured from aggregates.

## Human oversight

The training cost sweep chooses 0.60 for proactive action. The upper cutoff 0.70 is the lowest-cost sweep point at least 0.10 above the primary cutoff, reserving calls for higher scores.

| band              | action             |   orders_per_1000 |   false_actions_per_1000 |   missed_cancellations_per_1000 |
|:------------------|:-------------------|------------------:|-------------------------:|--------------------------------:|
| Below cutoff      | No action          |         831.52174 |                  0.00000 |                        28.01003 |
| Confirmation band | Proactive message  |          74.41472 |                 65.63545 |                         0.00000 |
| High band         | Human support call |          94.06355 |                 65.21739 |                         0.00000 |

The exercise prices unnecessary outreach at INR 15 and missed cancellations at INR 120. Those are proxies for both outreach tiers until message and call costs are measured.
