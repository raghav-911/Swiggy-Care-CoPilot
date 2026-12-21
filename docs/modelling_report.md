# Modelling report — Part B

## Customer segmentation

Selected K: **3**. The inertia curvature elbow is K=3; silhouette selected the best-separated K in its immediate neighborhood.

|      k |   inertia |   silhouette |
|-------:|----------:|-------------:|
| 2.0000 | 1473.6338 |       0.5337 |
| 3.0000 |  465.9061 |       0.7000 |
| 4.0000 |  362.4480 |       0.5825 |
| 5.0000 |  305.2331 |       0.5777 |
| 6.0000 |  260.3505 |       0.4919 |

### Segment profiles

|   segment |   customer_count |   orders_last_90d |   avg_order_value_inr |   customer_tenure_days |   positive_orders |   order_count |   order_level_refund_rate | business_name         |
|----------:|-----------------:|------------------:|----------------------:|-----------------------:|------------------:|--------------:|--------------------------:|:----------------------|
|         0 |              366 |             2.221 |               325.948 |                 60.986 |                77 |           675 |                     0.114 | Active Customers      |
|         1 |              412 |            14.005 |               278.585 |                704.573 |               258 |          2605 |                     0.099 | Established Customers |
|         2 |              270 |             5.122 |               740.004 |                510.993 |                92 |           720 |                     0.128 | High Basket Customers |

## Stratified split

|   refund_requested |   train |   test |
|-------------------:|--------:|-------:|
|                  0 |    2858 |    715 |
|                  1 |     342 |     85 |

The always-no-refund baseline accuracy is the majority-class proportion. Accuracy is misleading because it can look high while missing every refund request.

## Test-set model metrics (default threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC AUC | Confusion matrix [[TN,FP],[FN,TP]] |
|---|---:|---:|---:|---:|---:|---|
| Always no refund baseline | 0.8938 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | `[[715, 0], [85, 0]]` |
| Logistic Regression | 0.7375 | 0.2428 | 0.6941 | 0.3598 | 0.7966 | `[[531, 184], [26, 59]]` |
| Random Forest tuned | 0.7525 | 0.2489 | 0.6588 | 0.3613 | 0.7887 | `[[546, 169], [29, 56]]` |
| XGBoost tuned | 0.9137 | 1.0000 | 0.1882 | 0.3168 | 0.7942 | `[[715, 0], [69, 16]]` |

## Cross-validation and overfitting

| model               |   mean_roc_auc |   std_roc_auc |   mean_train_roc_auc |
|:--------------------|---------------:|--------------:|---------------------:|
| Logistic Regression |         0.7640 |        0.0329 |               0.7963 |
| Random Forest tuned |         0.7731 |        0.0308 |               0.8447 |
| XGBoost tuned       |         0.7743 |        0.0312 |               0.8085 |

Champion by training-only 5-fold ROC AUC: **XGBoost tuned**, mean 0.7743; mean training-fold ROC AUC 0.8085.
The difference between training-fold and validation-fold scores is the observed overfit gap; the test set was not used for model selection.

## Hyperparameter searches

Random Forest GridSearchCV: 9 combinations; best parameters `{'max_depth': 4, 'n_estimators': 60}`; best 5-fold ROC AUC 0.7731.
XGBoost RandomizedSearchCV: n_iter=5 over 5 sampled combinations; best parameters `{'subsample': 1.0, 'n_estimators': 100, 'min_child_weight': 3, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.8}`; best 5-fold ROC AUC 0.7743.

### Random Forest search scores

| parameters                               |   mean_roc_auc |   std_roc_auc |
|:-----------------------------------------|---------------:|--------------:|
| {'max_depth': 4, 'n_estimators': 60}     |         0.7731 |        0.0308 |
| {'max_depth': 4, 'n_estimators': 100}    |         0.7716 |        0.0289 |
| {'max_depth': 4, 'n_estimators': 140}    |         0.7707 |        0.0296 |
| {'max_depth': 8, 'n_estimators': 60}     |         0.7646 |        0.0204 |
| {'max_depth': 8, 'n_estimators': 100}    |         0.7661 |        0.0176 |
| {'max_depth': 8, 'n_estimators': 140}    |         0.7654 |        0.0175 |
| {'max_depth': None, 'n_estimators': 60}  |         0.7473 |        0.0156 |
| {'max_depth': None, 'n_estimators': 100} |         0.7483 |        0.0204 |
| {'max_depth': None, 'n_estimators': 140} |         0.7489 |        0.0183 |

### XGBoost sampled search scores

| parameters                                                                                                                     |   mean_roc_auc |   std_roc_auc |
|:-------------------------------------------------------------------------------------------------------------------------------|---------------:|--------------:|
| {'subsample': 0.8, 'n_estimators': 60, 'min_child_weight': 3, 'max_depth': 3, 'learning_rate': 0.12, 'colsample_bytree': 0.8}  |         0.7635 |        0.0267 |
| {'subsample': 0.8, 'n_estimators': 60, 'min_child_weight': 1, 'max_depth': 2, 'learning_rate': 0.12, 'colsample_bytree': 0.8}  |         0.7721 |        0.0271 |
| {'subsample': 1.0, 'n_estimators': 140, 'min_child_weight': 3, 'max_depth': 3, 'learning_rate': 0.12, 'colsample_bytree': 0.8} |         0.7374 |        0.0099 |
| {'subsample': 1.0, 'n_estimators': 100, 'min_child_weight': 3, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.8} |         0.7743 |        0.0312 |
| {'subsample': 0.8, 'n_estimators': 60, 'min_child_weight': 1, 'max_depth': 3, 'learning_rate': 0.03, 'colsample_bytree': 1.0}  |         0.7684 |        0.0327 |
ROC AUC was selected because it evaluates ranking across thresholds and is less tied to the majority class than accuracy.

## Cost-based threshold

False positives cost INR 15; false negatives cost INR 120.
|   threshold |       tn |      fp |      fn |      tp |   total_cost_inr |   precision |   recall |     f1 |
|------------:|---------:|--------:|--------:|--------:|-----------------:|------------:|---------:|-------:|
|      0.2000 | 656.0000 | 59.0000 | 46.0000 | 39.0000 |        6405.0000 |      0.3980 |   0.4588 | 0.4262 |
|      0.3000 | 704.0000 | 11.0000 | 62.0000 | 23.0000 |        7605.0000 |      0.6765 |   0.2706 | 0.3866 |
|      0.4000 | 714.0000 |  1.0000 | 66.0000 | 19.0000 |        7935.0000 |      0.9500 |   0.2235 | 0.3619 |
|      0.5000 | 715.0000 |  0.0000 | 69.0000 | 16.0000 |        8280.0000 |      1.0000 |   0.1882 | 0.3168 |
Selected `RISK_THRESHOLD = 0.2`. The required table uses the held-out test labels, so this threshold has test-set information leakage and its reported cost is optimistic for future data. A production threshold should be selected using a validation set or nested cross-validation.

## Regularization and interpretation

L1 logistic regression set 5 coefficients to zero and removed: promised_eta_min, cuisine_category_North Indian, payment_mode_Wallet, distance_band_short, segment_1. L2 zero coefficients: 0.
Random Forest OOB score: 0.7422.

### Random Forest feature importance

|                      |   impurity importance |
|:---------------------|----------------------:|
| delay_ratio          |               0.25902 |
| delay_min            |               0.23524 |
| actual_delivery_min  |               0.20767 |
| restaurant_rating    |               0.06397 |
| order_hour           |               0.04200 |
| delivery_distance_km |               0.02734 |
| promised_eta_min     |               0.02538 |
| avg_order_value_inr  |               0.01587 |
| value_per_item       |               0.01377 |
| order_value_inr      |               0.01354 |

### Permutation importance (ROC AUC decrease; same ten features)

|                      |   mean AUC decrease |
|:---------------------|--------------------:|
| delay_ratio          |             0.03828 |
| restaurant_rating    |             0.01841 |
| actual_delivery_min  |             0.01813 |
| delay_min            |             0.01725 |
| delivery_distance_km |             0.00120 |
| order_value_inr      |             0.00014 |
| value_per_item       |            -0.00026 |
| avg_order_value_inr  |            -0.00028 |
| promised_eta_min     |            -0.00105 |
| order_hour           |            -0.00398 |

High ranking for delay and rating features is consistent with the synthetic label construction. Small or negative permutation effects suggest weak or noisy signal; importance is not causal evidence.

## Fairness slice at selected threshold

|               |   sample_size |   positive_cases |   predicted_risk_share |   recall |   precision |
|:--------------|--------------:|-----------------:|-----------------------:|---------:|------------:|
| Metro         |      634.0000 |          67.0000 |                 0.1057 |   0.4478 |      0.4478 |
| Tier-2        |      166.0000 |          18.0000 |                 0.1867 |   0.5000 |      0.2903 |
| absolute_gaps |      nan      |         nan      |                 0.0811 |   0.0522 |      0.1574 |

The largest observed gap is 0.1574; this is a modest descriptive difference in these synthetic test slices, but it cannot establish real-world acceptability. Before use, validate on representative data; if a gap is material, review label quality, group-specific decision costs, and human-review capacity.
