# Data audit

- Shape: **4001 rows × 17 columns**
- Fully duplicated rows: **1**

## Column types

| Column | Type | Missing |
|---|---|---:|
| `order_id` | `str` | 0 |
| `customer_id` | `str` | 0 |
| `order_date` | `str` | 0 |
| `city` | `str` | 0 |
| `city_tier` | `str` | 0 |
| `cuisine_category` | `str` | 0 |
| `payment_mode` | `str` | 0 |
| `weather` | `str` | 0 |
| `item_count` | `int64` | 0 |
| `membership_level` | `str` | 0 |
| `customer_age` | `float64` | 90 |
| `order_value_inr` | `float64` | 0 |
| `delivery_distance_km` | `float64` | 0 |
| `promised_delivery_min` | `int64` | 0 |
| `actual_delivery_min` | `int64` | 0 |
| `restaurant_rating` | `float64` | 115 |
| `refund_requested` | `int64` | 0 |

## Numeric descriptive statistics

```text
        item_count  customer_age  order_value_inr  delivery_distance_km  promised_delivery_min  actual_delivery_min  restaurant_rating  refund_requested
count  4001.000000    3911.00000      4001.000000           4001.000000            4001.000000          4001.000000        3886.000000       4001.000000
mean      3.339415      31.31910       239.849480              4.620597              40.035241            51.375656           3.884225          0.176206
std       1.529957       8.31905       160.311338              3.250250               8.951146            16.663376           0.701563          0.381043
min       1.000000      18.00000        90.000000              0.400000              25.000000            12.000000           1.300000          0.000000
25%       2.000000      25.00000       128.530000              2.230000              32.000000            40.000000           3.400000          0.000000
50%       3.000000      31.00000       196.840000              3.850000              40.000000            51.000000           3.900000          0.000000
75%       4.000000      37.00000       295.440000              6.220000              48.000000            63.000000           4.400000          0.000000
max      10.000000      65.00000      1499.720000             28.000000              55.000000           129.000000           5.000000          1.000000
```

## Cleaning decisions

Restaurant ratings are median-imputed because ratings are bounded and skew/outliers can pull a mean away from a typical rating. Customer ages are median-imputed because the median is robust to unusually young or old synthetic values. The selected medians are computed on the data at cleaning time; exact duplicates are removed first.
