# Modelling report — Part B

## Customer segmentation

Selected K: **4**. The inertia curvature elbow is K=4; silhouette selected the best-separated K in its immediate neighborhood.

|      k |   inertia |   silhouette |
|-------:|----------:|-------------:|
| 2.0000 | 3116.3112 |       0.3139 |
| 3.0000 | 2385.5935 |       0.3390 |
| 4.0000 | 1787.5395 |       0.3500 |
| 5.0000 | 1533.6571 |       0.3238 |
| 6.0000 | 1300.1247 |       0.3435 |

### Segment profiles

|   segment_id |   customer_count |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   positive_orders |   orders_for_refund_rate |   order_level_refund_rate | business_name         |
|-------------:|-----------------:|------------------:|----------------------:|-----------------------:|------------------:|-------------------------:|--------------------------:|:----------------------|
|            0 |              558 |             0.000 |               215.115 |                286.032 |           242.000 |                 1403.000 |                     0.172 | Established Customers |
|            1 |              444 |             1.432 |               196.558 |                298.685 |           123.000 |                  636.000 |                     0.193 | Most Active Customers |
|            2 |              259 |             1.127 |               202.908 |                108.807 |            54.000 |                  357.000 |                     0.151 | Newer Customers       |
|            3 |              135 |             0.570 |               555.204 |                257.096 |            42.000 |                  191.000 |                     0.220 | High Basket Customers |

## Stratified split

|   refund_requested |   train |   test |
|-------------------:|--------:|-------:|
|                  0 |    2634 |    659 |
|                  1 |     566 |    141 |

The always-no-refund baseline accuracy is the majority-class proportion. Accuracy is misleading because it can look high while missing every refund request.

## Test-set model metrics (default threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | Confusion matrix [[TN,FP],[FN,TP]] |
|---|---:|---:|---:|---:|---:|---|
| Always no refund baseline | 0.8237 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | `[[659, 0], [141, 0]]` |
| Logistic Regression | 0.6775 | 0.2947 | 0.5957 | 0.3944 | 0.6967 | `[[458, 201], [57, 84]]` |
| Random Forest tuned | 0.6725 | 0.2963 | 0.6241 | 0.4018 | 0.7009 | `[[450, 209], [53, 88]]` |
| XGBoost tuned | 0.8225 | 0.4545 | 0.0355 | 0.0658 | 0.7038 | `[[653, 6], [136, 5]]` |

## Cross-validation and overfitting

| model               |   mean_roc_auc |   std_roc_auc |   mean_train_roc_auc |
|:--------------------|---------------:|--------------:|---------------------:|
| Logistic Regression |         0.7059 |        0.0177 |               0.7361 |
| Random Forest tuned |         0.7151 |        0.0184 |               0.7811 |
| XGBoost tuned       |         0.7200 |        0.0221 |               0.7490 |

Champion by training-only 5-fold ROC AUC: **XGBoost tuned**, mean 0.7200; mean training-fold ROC AUC 0.7490.
The difference between training-fold and validation-fold scores is the observed overfit gap; the test set was not used for model selection.

## Hyperparameter searches

Random Forest GridSearchCV: 9 combinations; best parameters `{'max_depth': 4, 'n_estimators': 60}`; best 5-fold ROC AUC 0.7151.
XGBoost RandomizedSearchCV: n_iter=5 over 5 sampled combinations; best parameters `{'subsample': 1.0, 'n_estimators': 100, 'min_child_weight': 3, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.8}`; best 5-fold ROC AUC 0.7200.

### Random Forest search scores

| parameters                               |   mean_roc_auc |   std_roc_auc |
|:-----------------------------------------|---------------:|--------------:|
| {'max_depth': 4, 'n_estimators': 60}     |         0.7151 |        0.0184 |
| {'max_depth': 4, 'n_estimators': 100}    |         0.7137 |        0.0188 |
| {'max_depth': 4, 'n_estimators': 140}    |         0.7142 |        0.0181 |
| {'max_depth': 8, 'n_estimators': 60}     |         0.7019 |        0.0204 |
| {'max_depth': 8, 'n_estimators': 100}    |         0.7016 |        0.0165 |
| {'max_depth': 8, 'n_estimators': 140}    |         0.7025 |        0.0156 |
| {'max_depth': None, 'n_estimators': 60}  |         0.6904 |        0.0183 |
| {'max_depth': None, 'n_estimators': 100} |         0.6912 |        0.0132 |
| {'max_depth': None, 'n_estimators': 140} |         0.6936 |        0.0120 |

### XGBoost sampled search scores

| parameters                                                                                                                     |   mean_roc_auc |   std_roc_auc |
|:-------------------------------------------------------------------------------------------------------------------------------|---------------:|--------------:|
| {'subsample': 0.8, 'n_estimators': 60, 'min_child_weight': 3, 'max_depth': 3, 'learning_rate': 0.12, 'colsample_bytree': 0.8}  |         0.7008 |        0.0206 |
| {'subsample': 0.8, 'n_estimators': 60, 'min_child_weight': 1, 'max_depth': 2, 'learning_rate': 0.12, 'colsample_bytree': 0.8}  |         0.7132 |        0.0200 |
| {'subsample': 1.0, 'n_estimators': 140, 'min_child_weight': 3, 'max_depth': 3, 'learning_rate': 0.12, 'colsample_bytree': 0.8} |         0.6892 |        0.0202 |
| {'subsample': 1.0, 'n_estimators': 100, 'min_child_weight': 3, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.8} |         0.7200 |        0.0221 |
| {'subsample': 0.8, 'n_estimators': 60, 'min_child_weight': 1, 'max_depth': 3, 'learning_rate': 0.03, 'colsample_bytree': 1.0}  |         0.7180 |        0.0214 |
ROC AUC was selected because it evaluates ranking across thresholds and is less tied to the majority class than accuracy.

## Cost-based threshold

False positives cost INR 15; false negatives cost INR 120.
|   threshold |   false_positives |   false_negatives |   total_cost_inr |   precision |   recall |
|------------:|------------------:|------------------:|-----------------:|------------:|---------:|
|      0.2000 |          169.0000 |           65.0000 |       10335.0000 |      0.3102 |   0.5390 |
|      0.3000 |           58.0000 |           98.0000 |       12630.0000 |      0.4257 |   0.3050 |
|      0.4000 |           22.0000 |          125.0000 |       15330.0000 |      0.4211 |   0.1135 |
|      0.5000 |            6.0000 |          136.0000 |       16410.0000 |      0.4545 |   0.0355 |
Selected `RISK_THRESHOLD = 0.2`. The required table uses the held-out test labels, so this threshold has test-set information leakage and its reported cost is optimistic for future data. A production threshold should be selected using a validation set or nested cross-validation.

## Regularization and interpretation

L1 logistic regression set 8 coefficients to zero and removed: city_tier_Tier2, cuisine_category_Chinese, payment_mode_Card, payment_mode_UPI, weather_Rain, distance_band_medium, distance_band_short, segment_0. L2 zero coefficients: 0.
Random Forest OOB score: 0.6581.

### Random Forest feature importance

|                       |   impurity importance |
|:----------------------|----------------------:|
| delay_min             |               0.32225 |
| delay_ratio           |               0.21315 |
| actual_delivery_min   |               0.17206 |
| restaurant_rating     |               0.06761 |
| delivery_distance_km  |               0.03216 |
| promised_delivery_min |               0.02431 |
| order_value_inr       |               0.01510 |
| customer_age          |               0.01422 |
| value_per_item        |               0.01376 |
| cuisine_category_Cafe |               0.01181 |

### Permutation importance (ROC AUC decrease; same ten features)

|                       |   mean AUC decrease |
|:----------------------|--------------------:|
| delay_min             |             0.05671 |
| delay_ratio           |             0.03115 |
| actual_delivery_min   |             0.00721 |
| promised_delivery_min |             0.00172 |
| order_value_inr       |             0.00055 |
| value_per_item        |             0.00005 |
| customer_age          |            -0.00032 |
| delivery_distance_km  |            -0.00151 |
| cuisine_category_Cafe |            -0.00156 |
| restaurant_rating     |            -0.00186 |

High ranking for delay and rating features is consistent with the synthetic label construction. Small or negative permutation effects suggest weak or noisy signal; importance is not causal evidence.

## Fairness slice at selected threshold

|               |   sample_size |   positive_cases |   predicted_risk_share |   recall |   precision |
|:--------------|--------------:|-----------------:|-----------------------:|---------:|------------:|
| Metro         |      405.0000 |          72.0000 |                 0.2815 |   0.5556 |      0.3509 |
| Tier-2        |      271.0000 |          49.0000 |                 0.3690 |   0.6122 |      0.3000 |
| absolute_gaps |      nan      |         nan      |                 0.0875 |   0.0567 |      0.0509 |

The largest observed gap is 0.0875; this is a modest descriptive difference in these synthetic test slices, but it cannot establish real-world acceptability. Before use, validate on representative data; if a gap is material, review label quality, group-specific decision costs, and human-review capacity.
