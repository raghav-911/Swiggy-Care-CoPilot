# Exploratory data analysis

## Five-number summaries

| Statistic | order_value_inr | delivery_distance_km | actual_delivery_min | restaurant_rating |
|---|---:|---:|---:|---:|
| min | 95.000 | 0.400 | 13.000 | 2.500 |
| 25% | 244.750 | 2.400 | 39.000 | 3.700 |
| 50% | 312.000 | 3.700 | 49.000 | 4.100 |
| 75% | 430.000 | 5.400 | 59.000 | 4.400 |
| max | 8874.000 | 14.000 | 290.000 | 5.000 |

## Skew and IQR outliers

The largest absolute skew is `order_value_inr` (12.3420); its long tail reflects a small number of unusually large values relative to typical observations.

| Column | Lower fence | Upper fence | Outlier count |
|---|---:|---:|---:|
| order_value_inr | -33.125 | 707.875 | 421 |
| delivery_distance_km | -2.100 | 9.900 | 106 |
| actual_delivery_min | 9.000 | 89.000 | 108 |
| restaurant_rating | 2.650 | 5.450 | 13 |

## Correlation with refund_requested, sorted by absolute value

| Numeric column | Correlation |
|---|---:|
| actual_delivery_min | 0.33432 |
| restaurant_rating | -0.12036 |
| order_hour | 0.07692 |
| items_count | 0.05116 |
| orders_last_90d | -0.03367 |
| avg_order_value_inr | 0.03337 |
| delivery_distance_km | 0.01971 |
| promised_eta_min | 0.01701 |
| customer_tenure_days | -0.01539 |
| customer_age | -0.00618 |
| order_value_inr | 0.00041 |

## Refund rate by city_tier

| Group | Orders | Refund rate |
|---|---:|---:|
| Tier-2 | 838 | 13.13% |
| Metro | 3242 | 10.06% |

## Refund rate by payment_mode

| Group | Orders | Refund rate |
|---|---:|---:|
| Cash on Delivery | 696 | 12.07% |
| Wallet | 418 | 11.48% |
| Card | 758 | 10.95% |
| UPI | 2208 | 10.01% |

## Refund rate by weather

| Group | Orders | Refund rate |
|---|---:|---:|
| Rain | 781 | 14.47% |
| Clear | 3299 | 9.79% |
