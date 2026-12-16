# ETA model card

Intended use is an order-time estimate in the app for the five synthetic cities. The model uses the 9,568 orders in the Part A training split and the restaurant catalog.

Overall held-out RMSE 4.915 minutes.

| city      |   orders |    RMSE |
|:----------|---------:|--------:|
| Bengaluru |      518 | 4.63276 |
| Delhi     |      450 | 4.72495 |
| Hyderabad |      426 | 4.91968 |
| Mumbai    |      525 | 4.81511 |
| Pune      |      473 | 5.46728 |

A point estimate can be unreliable on unusual routes or missing distance. Review error across neighbourhoods and weather before using the estimates in a live product.
