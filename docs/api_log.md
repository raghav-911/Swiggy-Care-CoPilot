# API and prediction performance log - Part F

## Local server

Startup command: `.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000` from the repository root. The requests below were sent over HTTP to the local Uvicorn server.
## Endpoint request and response examples

### `/predict-risk`

**Request 1 - HTTP 200, 221.487 ms**

Request JSON:
```json
{
    "promised_eta_min":  33,
    "actual_delivery_min":  57,
    "items_count":  4,
    "is_high_value_order":  true,
    "delivery_distance_km":  3,
    "city_tier":  "Metro",
    "weather":  "Clear",
    "order_id":  "ORD001627",
    "order_date":  "2026-03-16",
    "order_value_inr":  864,
    "cuisine_category":  "Biryani",
    "customer_id":  "C0878",
    "restaurant_rating":  3.4,
    "membership_level":  "Silver",
    "customer_tenure_days":  654,
    "city":  "Mumbai",
    "avg_order_value_inr":  766,
    "payment_mode":  "UPI",
    "orders_last_90d":  4,
    "customer_age":  29,
    "order_hour":  22
}
```

Response JSON:
```json
{
    "risk_probability":  0.22947591543197632,
    "risk_threshold":  0.2,
    "risk_flag":  true
}
```

**Request 2 - HTTP 200, 30.387 ms**

Request JSON:
```json
{
    "promised_eta_min":  44,
    "actual_delivery_min":  55,
    "items_count":  4,
    "is_high_value_order":  false,
    "delivery_distance_km":  6.5,
    "city_tier":  "Tier-2",
    "weather":  "Clear",
    "order_id":  "ORD001259",
    "order_date":  "2026-06-17",
    "order_value_inr":  276,
    "cuisine_category":  "North Indian",
    "customer_id":  "C0788",
    "restaurant_rating":  4.1,
    "membership_level":  "Gold",
    "customer_tenure_days":  633,
    "city":  "Jaipur",
    "avg_order_value_inr":  337,
    "payment_mode":  "UPI",
    "orders_last_90d":  21,
    "customer_age":  21,
    "order_hour":  14
}
```

Response JSON:
```json
{
    "risk_probability":  0.05198075249791145,
    "risk_threshold":  0.2,
    "risk_flag":  false
}
```

**Invalid request 3 - HTTP 422, 2.238 ms**

Request JSON:
```json
{
    "customer_id":  "invalid"
}
```

Response JSON:
```json
{
    "detail":  [
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "order_id"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "order_date"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "order_hour"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "city"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "city_tier"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "cuisine_category"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "membership_level"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "payment_mode"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "weather"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "items_count"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "order_value_inr"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "delivery_distance_km"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "promised_eta_min"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "actual_delivery_min"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "restaurant_rating"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "customer_age"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "customer_tenure_days"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "orders_last_90d"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "avg_order_value_inr"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   },
                   {
                       "type":  "missing",
                       "loc":  [
                                   "body",
                                   "is_high_value_order"
                               ],
                       "msg":  "Field required",
                       "input":  {
                                     "customer_id":  "invalid"
                                 }
                   }
               ]
}
```

### `/triage`

**Request 1 - HTTP 200, 398.693 ms**

Request JSON:
```json
{
    "text":  "My food arrived cold and spilled"
}
```

Response JSON:
```json
{
    "category":  "food_quality",
    "confidence":  0.9801602959632874
}
```

**Request 2 - HTTP 200, 183.795 ms**

Request JSON:
```json
{
    "text":  "My UPI payment failed"
}
```

Response JSON:
```json
{
    "category":  "payment_failure",
    "confidence":  0.9766585230827332
}
```

**Invalid request 3 - HTTP 422, 2.004 ms**

Request JSON:
```json
{
    "text":  " "
}
```

Response JSON:
```json
{
    "detail":  "text must contain non-whitespace characters"
}
```

### `/ask`

**Request 1 - HTTP 200, 381.719 ms**

Request JSON:
```json
{
    "message":  "My name is Aarav from Pune.",
    "session_id":  "api-log"
}
```

Response JSON:
```json
{
    "answer":  "Your name is Aarav.",
    "trace":  [
                  {
                      "thought":  "Classify the incoming ticket for routing context.",
                      "action":  "classify_ticket",
                      "action_input":  "My name is Aarav from Pune.",
                      "observation":  {
                                          "category":  "app_or_account",
                                          "confidence":  0.5436517000198364
                                      }
                  },
                  {
                      "thought":  "Combine validated tool observations and session memory into a concise response.",
                      "action":  "observe",
                      "action_input":  {
                                           "tools":  [

                                                     ],
                                           "turn_number":  1
                                       },
                      "observation":  "Your name is Aarav."
                  }
              ]
}
```

**Request 2 - HTTP 200, 211.236 ms**

Request JSON:
```json
{
    "message":  "What city am I from?",
    "session_id":  "api-log"
}
```

Response JSON:
```json
{
    "answer":  "You told me you are from Pune.",
    "trace":  [
                  {
                      "thought":  "Classify the incoming ticket for routing context.",
                      "action":  "classify_ticket",
                      "action_input":  "What city am I from?",
                      "observation":  {
                                          "category":  "app_or_account",
                                          "confidence":  0.4463828206062317
                                      }
                  },
                  {
                      "thought":  "Combine validated tool observations and session memory into a concise response.",
                      "action":  "observe",
                      "action_input":  {
                                           "tools":  [

                                                     ],
                                           "turn_number":  2
                                       },
                      "observation":  "You told me you are from Pune."
                  }
              ]
}
```

**Invalid request 3 - HTTP 422, 2.329 ms**

Request JSON:
```json
{
    "message":  " ",
    "session_id":  "api-log"
}
```

Response JSON:
```json
{
    "detail":  "message must contain non-whitespace characters"
}
```

## Batch versus real-time risk prediction

On the local environment, 100 `predict_one` calls took 4.130706 seconds (41.307 ms per order). `predict_batch` scored 4,000 orders in 0.441619 seconds (0.1104 ms per order), including the required first-20 agreement check. The output is `data/processed/risk_predictions_batch.csv`; batch and individual probabilities matched within the `1e-9` check.

Use `predict_one` for an immediate score during a live support flow. Use `predict_batch` for a scheduled list of orders to review, monitoring, or analysis where many records can be scored together.
