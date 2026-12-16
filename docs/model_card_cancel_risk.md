# Cancellation risk model card

Use the score for confirmation or human review, with cutoff 0.60. Training uses the synthetic Part A split. The threshold comes from training out-of-fold costs.

Held-out average precision 0.3386; cost INR 5324.00 per thousand.

| city      |   orders |   positives |   selection_rate |   true_positive_rate |   false_positive_rate |   precision |
|:----------|---------:|------------:|-----------------:|---------------------:|----------------------:|------------:|
| Bengaluru |      518 |          33 |          0.16795 |              0.45455 |               0.14845 |     0.17241 |
| Delhi     |      450 |          25 |          0.15333 |              0.60000 |               0.12706 |     0.21739 |
| Hyderabad |      426 |          29 |          0.17136 |              0.62069 |               0.13854 |     0.24658 |
| Mumbai    |      525 |          29 |          0.17905 |              0.65517 |               0.15121 |     0.20213 |
| Pune      |      473 |          41 |          0.16913 |              0.56098 |               0.13194 |     0.28750 |

The score is model output under class weighting. Review calibration and subgroup stability before using it for higher-stakes actions. Customers retain access to support.
