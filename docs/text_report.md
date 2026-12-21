# Ticket text classification — Part C

## Text cleaning

`clean_text` lowercases; removes URLs, mentions, hashtags, order references, punctuation, and digits in that order; then tokenizes into alphabetic tokens. `preprocess` removes scikit-learn English stop words and applies NLTK Porter stemming.

| Original ticket | Cleaned tokens |
|---|---|
| I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed |
| GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent |
| CARD WAS CHARGED AND THE APP SAYS PAYMENT PENDING, THIS IS URGENT | card was charged and the app says payment pending this is urgent |
| incomplete order delivered, the raita is absent https://help.example.com/t/6474 | incomplete order delivered the raita is absent |
| order delayed by almost an hour, nobody is updating me, thanks | order delayed by almost an hour nobody is updating me thanks |

## Bag of Words and TF-IDF

Bag-of-Words: vocabulary=170, shape=(900, 170), zero cells=96.09%.
TF-IDF: vocabulary=170, shape=(900, 170), zero cells=96.09%.

### Manual TF-IDF calculation

Ticket index 80, term `packag`: count=1, document length=14, document frequency=23.
TF = 1 / 14 = 0.071429; IDF = ln(900 / 23) = 3.666901; manual TF-IDF = 0.261921.

Five highest manual TF-IDF terms for that ticket:

- `packag`: 0.261921
- `blank`: 0.258881
- `code`: 0.258881
- `doe`: 0.258881
- `field`: 0.258881

## Class balance

| Category | Tickets |
|---|---:|
| late_delivery | 150 |
| wrong_or_missing_item | 150 |
| payment_failure | 150 |
| refund_status | 150 |
| food_quality | 150 |
| app_or_account | 150 |

## Shared split and classifier evaluation

Both classifiers use the same 80/20 stratified indices with `random_state=42` (180 test tickets). The TF-IDF vectorizer was fit on training text only.
MiniLM embedding matrix: shape (900, 384) (384 columns). PyTorch used 0.001 learning rate, Adam weight decay 1e-4, and dropout regularization for 120 epochs.

### Neural training loss every 10 epochs

| Epoch | Loss |
|---:|---:|
| 10 | 1.739955 |
| 20 | 1.603058 |
| 30 | 1.321672 |
| 40 | 0.902669 |
| 50 | 0.515025 |
| 60 | 0.291930 |
| 70 | 0.183973 |
| 80 | 0.143019 |
| 90 | 0.092398 |
| 100 | 0.075591 |
| 110 | 0.060550 |
| 120 | 0.060353 |

### TF-IDF + Logistic Regression

Macro-F1: **0.9266**

| Category | Precision | Recall | F1 |
|---|---:|---:|---:|
| late_delivery | 0.9333 | 0.9333 | 0.9333 |
| wrong_or_missing_item | 0.8788 | 0.9667 | 0.9206 |
| payment_failure | 1.0000 | 0.9333 | 0.9655 |
| refund_status | 0.9375 | 1.0000 | 0.9677 |
| food_quality | 0.9583 | 0.7667 | 0.8519 |
| app_or_account | 0.8788 | 0.9667 | 0.9206 |

Confusion matrix (rows=true, columns=predicted; category order above):

```text
[[28  0  0  0  1  1]
 [ 0 29  0  0  0  1]
 [ 1  0 28  0  0  1]
 [ 0  0  0 30  0  0]
 [ 1  3  0  2 23  1]
 [ 0  1  0  0  0 29]]
```

### MiniLM + PyTorch MLP

Macro-F1: **0.9665**

| Category | Precision | Recall | F1 |
|---|---:|---:|---:|
| late_delivery | 0.9667 | 0.9667 | 0.9667 |
| wrong_or_missing_item | 0.9667 | 0.9667 | 0.9667 |
| payment_failure | 1.0000 | 1.0000 | 1.0000 |
| refund_status | 0.9667 | 0.9667 | 0.9667 |
| food_quality | 0.9643 | 0.9000 | 0.9310 |
| app_or_account | 0.9375 | 1.0000 | 0.9677 |

Confusion matrix (rows=true, columns=predicted; category order above):

```text
[[29  0  0  0  1  0]
 [ 0 29  0  0  0  1]
 [ 0  0 30  0  0  0]
 [ 1  0  0 29  0  0]
 [ 0  1  0  1 27  1]
 [ 0  0  0  0  0 30]]
```

## Misclassified test tickets

Each row below is an actual test error; the likely reason is a brief interpretation of the ticket wording.

| Ticket text | True category | Predicted category by classifier | Likely reason |
|---|---|---|---|
| The wallet payment did not go through yet money is gone, also food still has not reached me after waiting so long!!! | payment_failure | TF-IDF + Logistic Regression: late_delivery | Short wording or overlapping support vocabulary gives limited context. |
| cannot log in, the otp never arrives on my phone, also they packed the wrong item and forgot the extra side, thanks | app_or_account | TF-IDF + Logistic Regression: wrong_or_missing_item | Short wording or overlapping support vocabulary gives limited context. |
| how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | refund_status | MiniLM + PyTorch MLP: late_delivery | Short wording or overlapping support vocabulary gives limited context. |
| THE FOOD WAS COLD AND TASTED STALE WHEN IT ARRIVED, ALSO RIDER KEEPS CIRCLING AND MY ORDER HAS NOT ARRIVED YET https://help.example.com/t/9313 | food_quality | TF-IDF + Logistic Regression: late_delivery | Short wording or overlapping support vocabulary gives limited context. |
| the food was cold and tasted stale when it arrived, also refund shows processed but I have not received it in my bank | food_quality | TF-IDF + Logistic Regression: refund_status | Short wording or overlapping support vocabulary gives limited context. |
| payment failed twice and the amount was still deducted, also my account got locked after a password reset attempt, kindly resolve | payment_failure | TF-IDF + Logistic Regression: app_or_account | Short wording or overlapping support vocabulary gives limited context. |
| My raita was not in the package at all, also unable to update my delivery address in the application, please help!!! | wrong_or_missing_item | TF-IDF + Logistic Regression: app_or_account; MiniLM + PyTorch MLP: app_or_account | Short wording or overlapping support vocabulary gives limited context. |
| The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | TF-IDF + Logistic Regression: refund_status; MiniLM + PyTorch MLP: refund_status | Short wording or overlapping support vocabulary gives limited context. |
| the masala dosa was spilled everywhere and the packing was leaking, also the item I paid for is missing in the delivery order #ORD001101 | food_quality | TF-IDF + Logistic Regression: wrong_or_missing_item | Short wording or overlapping support vocabulary gives limited context. |
| THE COLD COFFEE WAS SPILLED EVERYWHERE AND THE PACKING WAS LEAKING, ALSO MY ITEM WAS NOT IN THE PACKAGE AT ALL | food_quality | TF-IDF + Logistic Regression: wrong_or_missing_item | Short wording or overlapping support vocabulary gives limited context. |

Observed misclassified ticket text/category examples: 15; total model error predictions: 19. MiniLM + PyTorch MLP had the higher test macro-F1. The test comparison is descriptive and should be confirmed on fresh labeled data.
