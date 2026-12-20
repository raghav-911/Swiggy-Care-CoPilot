# Ticket text classification — Part C

## Text cleaning

`clean_text` lowercases; removes URLs, mentions, hashtags, order references, punctuation, and digits in that order; then tokenizes into alphabetic tokens. `preprocess` removes scikit-learn English stop words and applies NLTK Porter stemming.

| Original ticket | Cleaned tokens |
|---|---|
| I was charged twice for this order. | i was charged twice for this order |
| Please update my delivery instructions. | please update my delivery instructions |
| I want my money back for this order. | i want my money back for this order |
| The food was cold and poor quality. | the food was cold and poor quality |
| The food was cold and poor quality. | the food was cold and poor quality |

## Bag of Words and TF-IDF

Bag-of-Words: vocabulary=30, shape=(1200, 30), zero cells=89.61%.
TF-IDF: vocabulary=30, shape=(1200, 30), zero cells=89.61%.

### Manual TF-IDF calculation

Ticket index 3, term `food`: count=1, document length=4, document frequency=100.
TF = 1 / 4 = 0.250000; IDF = ln(1200 / 100) = 2.484907; manual TF-IDF = 0.621227.

Five highest manual TF-IDF terms for that ticket:

- `cold`: 0.621227
- `food`: 0.621227
- `poor`: 0.621227
- `qualiti`: 0.621227
- `account`: 0.000000

## Class balance

| Category | Tickets |
|---|---:|
| late_delivery | 191 |
| wrong_or_missing_item | 208 |
| payment_failure | 203 |
| refund_status | 186 |
| food_quality | 194 |
| app_or_account | 218 |

## Shared split and classifier evaluation

Both classifiers use the same 80/20 stratified indices with `random_state=42` (240 test tickets). The TF-IDF vectorizer was fit on training text only.
MiniLM embedding matrix: shape (1200, 384) (384 columns). PyTorch used 0.001 learning rate, Adam weight decay 1e-4, and dropout regularization for 120 epochs.

### Neural training loss every 10 epochs

| Epoch | Loss |
|---:|---:|
| 10 | 1.725668 |
| 20 | 1.570311 |
| 30 | 1.265013 |
| 40 | 0.839564 |
| 50 | 0.440905 |
| 60 | 0.273196 |
| 70 | 0.215457 |
| 80 | 0.179369 |
| 90 | 0.175094 |
| 100 | 0.166137 |
| 110 | 0.163262 |
| 120 | 0.163932 |

### TF-IDF + Logistic Regression

Macro-F1: **0.9309**

| Category | Precision | Recall | F1 |
|---|---:|---:|---:|
| late_delivery | 1.0000 | 0.8421 | 0.9143 |
| wrong_or_missing_item | 1.0000 | 0.9286 | 0.9630 |
| payment_failure | 1.0000 | 0.9250 | 0.9610 |
| refund_status | 1.0000 | 0.9459 | 0.9722 |
| food_quality | 0.8182 | 0.9231 | 0.8675 |
| app_or_account | 0.8302 | 1.0000 | 0.9072 |

Confusion matrix (rows=true, columns=predicted; category order above):

```text
[[32  0  0  0  1  5]
 [ 0 39  0  0  2  1]
 [ 0  0 37  0  3  0]
 [ 0  0  0 35  2  0]
 [ 0  0  0  0 36  3]
 [ 0  0  0  0  0 44]]
```

### MiniLM + PyTorch MLP

Macro-F1: **0.9309**

| Category | Precision | Recall | F1 |
|---|---:|---:|---:|
| late_delivery | 1.0000 | 0.8421 | 0.9143 |
| wrong_or_missing_item | 1.0000 | 0.9286 | 0.9630 |
| payment_failure | 1.0000 | 0.9250 | 0.9610 |
| refund_status | 1.0000 | 0.9459 | 0.9722 |
| food_quality | 0.8182 | 0.9231 | 0.8675 |
| app_or_account | 0.8302 | 1.0000 | 0.9072 |

Confusion matrix (rows=true, columns=predicted; category order above):

```text
[[32  0  0  0  1  5]
 [ 0 39  0  0  2  1]
 [ 0  0 37  0  3  0]
 [ 0  0  0 35  2  0]
 [ 0  0  0  0 36  3]
 [ 0  0  0  0  0 44]]
```

## Misclassified test tickets

Each row below is an actual test error; the likely reason is a brief interpretation of the ticket wording.

| Ticket text | True category | Predicted category by classifier | Likely reason |
|---|---|---|---|
| Please check my order. | payment_failure | TF-IDF + Logistic Regression: food_quality; MiniLM + PyTorch MLP: food_quality | Short wording or overlapping support vocabulary gives limited context. |
| I need help with my order. | food_quality | TF-IDF + Logistic Regression: app_or_account; MiniLM + PyTorch MLP: app_or_account | Short wording or overlapping support vocabulary gives limited context. |
| I need help with my order. | late_delivery | TF-IDF + Logistic Regression: app_or_account; MiniLM + PyTorch MLP: app_or_account | Short wording or overlapping support vocabulary gives limited context. |
| I need help with my order. | wrong_or_missing_item | TF-IDF + Logistic Regression: app_or_account; MiniLM + PyTorch MLP: app_or_account | Short wording or overlapping support vocabulary gives limited context. |
| Please check my order. | refund_status | TF-IDF + Logistic Regression: food_quality; MiniLM + PyTorch MLP: food_quality | Short wording or overlapping support vocabulary gives limited context. |
| Please check my order. | wrong_or_missing_item | TF-IDF + Logistic Regression: food_quality; MiniLM + PyTorch MLP: food_quality | Short wording or overlapping support vocabulary gives limited context. |
| Please check my order. | late_delivery | TF-IDF + Logistic Regression: food_quality; MiniLM + PyTorch MLP: food_quality | Short wording or overlapping support vocabulary gives limited context. |

Observed misclassified ticket text/category examples: 7; total model error predictions: 14. The models tied on test macro-F1; TF-IDF + Logistic Regression is selected as a deterministic tie-break because it is smaller and avoids embedding inference for routing. The test comparison is descriptive and should be confirmed on fresh labeled data.
