# Model registry

| Version | File | Training data | Model type | Key hyperparameters | Test ROC AUC | Test F1 | Date |
|---|---|---|---|---|---:|---:|---|
| v1 | `model_v1.pkl` | `data/processed/orders_model.csv` | Logistic Regression baseline | `class_weight=balanced`, `max_iter=2000`, `C=1.0` | 0.7966 | 0.3598 | 2026-12-21 |
| v2 | `model_v2.pkl` | `data/processed/orders_model.csv` | XGBoost tuned | `{'subsample': 1.0, 'n_estimators': 100, 'min_child_weight': 3, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.8}` | 0.7942 | 0.3168 | 2026-12-21 |

Segmenter: `segmenter.pkl`, K=3. `RISK_THRESHOLD=0.2` is the least-cost point in the required test-cost table; this use of test labels is disclosed in the report.