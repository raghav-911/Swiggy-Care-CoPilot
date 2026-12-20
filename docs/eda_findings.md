# Exploratory data analysis

## Five-number summaries

| Statistic | order_value_inr | delivery_distance_km | actual_delivery_min | restaurant_rating |
|---|---:|---:|---:|---:|
| min | 90.000 | 0.400 | 12.000 | 1.300 |
| 25% | 128.530 | 2.230 | 40.000 | 3.400 |
| 50% | 196.840 | 3.850 | 51.000 | 3.900 |
| 75% | 295.440 | 6.220 | 63.000 | 4.400 |
| max | 1499.720 | 28.000 | 129.000 | 5.000 |

## Skew and outliers

Largest absolute skew: **order_value_inr** (skewness 2.234). A positive skew indicates a long upper tail; this is expected for order spend where occasional large baskets sit above many ordinary orders.

| Column | Lower fence | Upper fence | Outlier count |
|---|---:|---:|---:|
| order_value_inr | -121.835 | 545.805 | 210 |
| delivery_distance_km | -3.755 | 12.205 | 122 |
| actual_delivery_min | 5.500 | 97.500 | 9 |
| restaurant_rating | 1.900 | 5.900 | 13 |

## Numeric correlations with refund_requested

| Feature | Correlation |
|---|---:|
| actual_delivery_min | 0.2405 |
| restaurant_rating | -0.1079 |
| delivery_distance_km | 0.0663 |
| promised_delivery_min | -0.0206 |
| customer_age | 0.0172 |
| order_value_inr | 0.0152 |
| item_count | -0.0008 |

## Feature preparation notes

`distance_band` uses right-closed bins: (−∞, 2] km = near; (2, 5] km = short; (5, 10] km = medium; (10, ∞) km = far. Features are not scaled here because scaling is model-dependent: tree models do not need it, while later distance-based or linear models can fit scaling inside their training pipeline to avoid leakage.

## Refund rates by city_tier

| Group | Refund rate |
|---|---:|
| Tier1 | 18.2192% |
| Tier2 | 17.2771% |
| Tier3 | 16.8576% |

## Refund rates by payment_mode

| Group | Refund rate |
|---|---:|
| Wallet | 19.3764% |
| UPI | 17.6071% |
| Cash | 17.3643% |
| Card | 17.2205% |

## Refund rates by weather

| Group | Refund rate |
|---|---:|
| Storm | 27.1255% |
| Rain | 22.8601% |
| Clear | 15.4508% |
| Hot | 13.5823% |
