# Data audit

- Raw shape: **4080 rows × 21 columns**
- Fully duplicated rows: **80**

## Per-column dtype and missing values

| Column | dtype | Missing |
|---|---|---:|
| `order_id` | `str` | 0 |
| `customer_id` | `str` | 0 |
| `order_date` | `str` | 0 |
| `order_hour` | `int64` | 0 |
| `city` | `str` | 0 |
| `city_tier` | `str` | 0 |
| `cuisine_category` | `str` | 0 |
| `membership_level` | `str` | 0 |
| `payment_mode` | `str` | 0 |
| `weather` | `str` | 0 |
| `items_count` | `int64` | 0 |
| `order_value_inr` | `int64` | 0 |
| `delivery_distance_km` | `float64` | 0 |
| `promised_eta_min` | `int64` | 0 |
| `actual_delivery_min` | `int64` | 0 |
| `restaurant_rating` | `float64` | 169 |
| `customer_age` | `float64` | 195 |
| `customer_tenure_days` | `int64` | 0 |
| `orders_last_90d` | `int64` | 0 |
| `avg_order_value_inr` | `int64` | 0 |
| `refund_requested` | `int64` | 0 |

## Numeric describe

|       |   order_hour |   items_count |   order_value_inr |   delivery_distance_km |   promised_eta_min |   actual_delivery_min |   restaurant_rating |   customer_age |   customer_tenure_days |   orders_last_90d |   avg_order_value_inr |   refund_requested |
|:------|-------------:|--------------:|------------------:|-----------------------:|-------------------:|----------------------:|--------------------:|---------------:|-----------------------:|------------------:|----------------------:|-------------------:|
| count |     4080.000 |      4080.000 |          4080.000 |               4080.000 |           4080.000 |              4080.000 |            3911.000 |       3885.000 |               4080.000 |          4080.000 |              4080.000 |           4080.000 |
| mean  |       17.283 |         3.589 |           397.344 |                  4.132 |             36.512 |                50.958 |               4.084 |         40.798 |                557.574 |            10.913 |               370.720 |              0.107 |
| std   |        3.780 |         1.584 |           370.400 |                  2.369 |              9.917 |                18.840 |               0.492 |         13.889 |                293.422 |             5.775 |               184.174 |              0.309 |
| min   |       10.000 |         1.000 |            95.000 |                  0.400 |             15.000 |                13.000 |               2.500 |         18.000 |                  3.000 |             1.000 |               156.000 |              0.000 |
| 25%   |       14.000 |         2.000 |           244.750 |                  2.400 |             29.000 |                39.000 |               3.700 |         28.000 |                417.750 |             5.000 |               262.000 |              0.000 |
| 50%   |       18.000 |         3.000 |           312.000 |                  3.700 |             35.000 |                49.000 |               4.100 |         41.000 |                588.000 |            13.000 |               298.500 |              0.000 |
| 75%   |       20.000 |         5.000 |           430.000 |                  5.400 |             42.000 |                59.000 |               4.400 |         53.000 |                755.000 |            15.000 |               355.000 |              0.000 |
| max   |       23.000 |         9.000 |          8874.000 |                 14.000 |             80.000 |               290.000 |               5.000 |         65.000 |               1309.000 |            22.000 |               963.000 |              1.000 |

## Cleaning choices

Exact duplicate rows are removed before imputation, leaving one row per order. Restaurant ratings are filled with the cleaned-data median because the median is robust to skew and extreme values; customer ages use the median because age is bounded and a typical age is more informative than an outlier-sensitive mean. The IQR high-value flag preserves unusual baskets for analysis instead of deleting potentially valid orders.

## Feature engineering choices

The distance bands use right-closed edges: (-∞, 2] km = near; (2, 5] km = short; (5, 10] km = medium; (10, ∞) km = far. Membership is explicitly encoded Basic=0, Silver=1, Gold=2; alphabetical integer codes would impose a different, incorrect order. Scaling is deferred to the modelling pipeline so scaling parameters can be fitted on the training split rather than leaking test-set information. Cleaning and customer segment features use all source rows by design, which is a known simplification.
