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
|            0 |              558 |             0.000 |               215.115 |                286.032 |           241.000 |                 1403.000 |                     0.172 | Established Customers |
|            1 |              444 |             1.432 |               196.558 |                298.685 |           122.000 |                  636.000 |                     0.192 | Most Active Customers |
|            2 |              259 |             1.127 |               202.908 |                108.807 |            54.000 |                  357.000 |                     0.151 | Newer Customers       |
|            3 |              135 |             0.570 |               555.204 |                257.096 |            42.000 |                  191.000 |                     0.220 | High Basket Customers |

## Stratified split

|   refund_requested |   train |   test |
|-------------------:|--------:|-------:|
|                  0 |    2636 |    659 |
|                  1 |     564 |    141 |

The always-no-refund baseline accuracy is the majority-class proportion. Accuracy is misleading because it can look high while missing every refund request.

## Test-set model metrics (default threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | Confusion matrix [[TN,FP],[FN,TP]] |
|---|---:|---:|---:|---:|---:|---|
| Always no refund baseline | 0.8237 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | `[[659, 0], [141, 0]]` |
| Logistic Regression | 0.6775 | 0.2990 | 0.6170 | 0.4028 | 0.6934 | `[[455, 204], [54, 87]]` |
| Random Forest tuned | 0.6725 | 0.2907 | 0.5957 | 0.3907 | 0.7078 | `[[454, 205], [57, 84]]` |
| XGBoost tuned | 0.8263 | 0.6000 | 0.0426 | 0.0795 | 0.7018 | `[[655, 4], [135, 6]]` |

## Cross-validation and overfitting

| model               |   mean_roc_auc |   std_roc_auc |   mean_train_roc_auc |
|:--------------------|---------------:|--------------:|---------------------:|
| Logistic Regression |         0.7089 |        0.0388 |               0.7344 |
| Random Forest tuned |         0.7087 |        0.0332 |               0.7774 |
| XGBoost tuned       |         0.7096 |        0.0318 |               0.7483 |

Champion by training-only 5-fold ROC AUC: **XGBoost tuned**, mean 0.7096; mean training-fold ROC AUC 0.7483.
The difference between training-fold and validation-fold scores is the observed overfit gap; the test set was not used for model selection.

## Hyperparameter searches

Random Forest GridSearchCV: 9 combinations; best parameters `{'max_depth': 4, 'n_estimators': 60}`; best 5-fold ROC AUC 0.7087.
XGBoost RandomizedSearchCV: n_iter=5 over 5 sampled combinations; best parameters `{'subsample': 1.0, 'n_estimators': 100, 'min_child_weight': 3, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.8}`; best 5-fold ROC AUC 0.7096.

### Random Forest search scores

| parameters                               |   mean_roc_auc |   std_roc_auc |
|:-----------------------------------------|---------------:|--------------:|
| {'max_depth': 4, 'n_estimators': 60}     |         0.7087 |        0.0332 |
| {'max_depth': 4, 'n_estimators': 100}    |         0.7085 |        0.0318 |
| {'max_depth': 4, 'n_estimators': 140}    |         0.7083 |        0.0330 |
| {'max_depth': 8, 'n_estimators': 60}     |         0.6985 |        0.0293 |
| {'max_depth': 8, 'n_estimators': 100}    |         0.6994 |        0.0277 |
| {'max_depth': 8, 'n_estimators': 140}    |         0.6999 |        0.0272 |
| {'max_depth': None, 'n_estimators': 60}  |         0.6859 |        0.0353 |
| {'max_depth': None, 'n_estimators': 100} |         0.6853 |        0.0335 |
| {'max_depth': None, 'n_estimators': 140} |         0.6841 |        0.0318 |

### XGBoost sampled search scores

| parameters                                                                                                                     |   mean_roc_auc |   std_roc_auc |
|:-------------------------------------------------------------------------------------------------------------------------------|---------------:|--------------:|
| {'subsample': 0.8, 'n_estimators': 60, 'min_child_weight': 3, 'max_depth': 3, 'learning_rate': 0.12, 'colsample_bytree': 0.8}  |         0.6904 |        0.0273 |
| {'subsample': 0.8, 'n_estimators': 60, 'min_child_weight': 1, 'max_depth': 2, 'learning_rate': 0.12, 'colsample_bytree': 0.8}  |         0.6989 |        0.0308 |
| {'subsample': 1.0, 'n_estimators': 140, 'min_child_weight': 3, 'max_depth': 3, 'learning_rate': 0.12, 'colsample_bytree': 0.8} |         0.6704 |        0.0248 |
| {'subsample': 1.0, 'n_estimators': 100, 'min_child_weight': 3, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.8} |         0.7096 |        0.0318 |
| {'subsample': 0.8, 'n_estimators': 60, 'min_child_weight': 1, 'max_depth': 3, 'learning_rate': 0.03, 'colsample_bytree': 1.0}  |         0.7065 |        0.0338 |
ROC AUC was selected because it evaluates ranking across thresholds and is less tied to the majority class than accuracy.

## Cost-based threshold

False positives cost INR 15; false negatives cost INR 120.
|   threshold |   false_positives |   false_negatives |   total_cost_inr |   precision |   recall |
|------------:|------------------:|------------------:|-----------------:|------------:|---------:|
|      0.2000 |          139.0000 |           77.0000 |       11325.0000 |      0.3153 |   0.4539 |
|      0.3000 |           75.0000 |           97.0000 |       12765.0000 |      0.3697 |   0.3121 |
|      0.4000 |           20.0000 |          128.0000 |       15660.0000 |      0.3939 |   0.0922 |
|      0.5000 |            4.0000 |          135.0000 |       16260.0000 |      0.6000 |   0.0426 |
Selected `RISK_THRESHOLD = 0.2`. The required table uses the held-out test labels, so this threshold has test-set information leakage and its reported cost is optimistic for future data. A production threshold should be selected using a validation set or nested cross-validation.

## Regularization and interpretation

L1 logistic regression set 6 coefficients to zero and removed: city_tier_Tier2, cuisine_category_Chinese, payment_mode_UPI, weather_Rain, distance_band_medium, segment_0. L2 zero coefficients: 0.
Random Forest OOB score: 0.6613.

### Random Forest feature importance

|                       |   impurity importance |
|:----------------------|----------------------:|
| delay_min             |               0.33877 |
| delay_ratio           |               0.23175 |
| actual_delivery_min   |               0.16895 |
| restaurant_rating     |               0.04661 |
| delivery_distance_km  |               0.03375 |
| promised_delivery_min |               0.02298 |
| order_value_inr       |               0.02169 |
| value_per_item        |               0.01554 |
| customer_age          |               0.01299 |
| order_dayofweek       |               0.01188 |

### Permutation importance (ROC AUC decrease; same ten features)

|                       |   mean AUC decrease |
|:----------------------|--------------------:|
| delay_min             |             0.05002 |
| delay_ratio           |             0.02551 |
| actual_delivery_min   |             0.01600 |
| restaurant_rating     |             0.00415 |
| order_value_inr       |             0.00146 |
| order_dayofweek       |             0.00136 |
| promised_delivery_min |            -0.00023 |
| delivery_distance_km  |            -0.00065 |
| value_per_item        |            -0.00120 |
| customer_age          |            -0.00179 |

High ranking for delay and rating features is consistent with the synthetic label construction. Small or negative permutation effects suggest weak or noisy signal; importance is not causal evidence.

## Fairness slice at selected threshold

|               |   sample_size |   positive_cases |   predicted_risk_share |   recall |   precision |
|:--------------|--------------:|-----------------:|-----------------------:|---------:|------------:|
| Metro         |      392.0000 |          67.0000 |                 0.2398 |   0.4179 |      0.2979 |
| Tier-2        |      283.0000 |          51.0000 |                 0.2580 |   0.4510 |      0.3151 |
| absolute_gaps |      nan      |         nan      |                 0.0182 |   0.0331 |      0.0172 |

The largest observed gap is 0.0331; this is a modest descriptive difference in these synthetic test slices, but it cannot establish real-world acceptability. Before use, validate on representative data; if a gap is material, review label quality, group-specific decision costs, and human-review capacity.
