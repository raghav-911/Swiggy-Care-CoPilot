# Model registry

| Version | Artifact | Description | Selection evidence |
|---|---|---|---|
| v1 | `model_v1.pkl` | Standardized class-weighted Logistic Regression baseline | Training split; ROC AUC test 0.6967 |
| v2 | `model_v2.pkl` | XGBoost tuned | Highest compared 5-fold training ROC AUC: 0.7200 |

Segmenter: `segmenter.pkl`, K=4. The decision threshold is 0.2; it was selected from test-set cost results to meet the brief and must be reselected on validation data before deployment.
