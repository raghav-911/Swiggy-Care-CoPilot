# API and prediction performance log — Part F

## Local server

Startup command: `python -m uvicorn app:app --host 127.0.0.1 --port 8000` from the repository root with `.venv` active. The server started successfully. The sandbox blocked separate-process localhost HTTP connections, so the endpoint JSON and response-time measurements below were captured by FastAPI TestClient through the same ASGI application. These timings measure application handling and serialization, not TCP/network latency.

## Endpoint requests

### `/predict-risk`

**Valid request — HTTP 200, 2246.081 ms**

Request JSON:
```json
{
  "customer_id": "CUST0001",
  "order_date": "2026-11-01",
  "order_value_inr": 350.0,
  "delivery_distance_km": 4.2,
  "promised_delivery_min": 35,
  "actual_delivery_min": 52,
  "restaurant_rating": 4.0,
  "customer_age": 29,
  "item_count": 2,
  "membership_level": "Silver",
  "city_tier": "Metro",
  "cuisine_category": "Indian",
  "payment_mode": "UPI",
  "weather": "Clear"
}
```
Response JSON:
```json
{
  "risk_probability": 0.17367374897003174,
  "risk_threshold": 0.2,
  "risk_flag": false
}
```

**Valid request — HTTP 200, 108.629 ms**

Request JSON:
```json
{
  "customer_id": "CUST0002",
  "order_date": "2026-11-01",
  "order_value_inr": 780.0,
  "delivery_distance_km": 8.1,
  "promised_delivery_min": 40,
  "actual_delivery_min": 101,
  "restaurant_rating": 2.5,
  "customer_age": 42,
  "item_count": 4,
  "membership_level": "Gold",
  "city_tier": "Tier2",
  "cuisine_category": "Chinese",
  "payment_mode": "Card",
  "weather": "Rain"
}
```
Response JSON:
```json
{
  "risk_probability": 0.6113760471343994,
  "risk_threshold": 0.2,
  "risk_flag": true
}
```

**Invalid request — HTTP 422, 9.952 ms**

Request JSON:
```json
{
  "customer_id": "CUST0001"
}
```
Response JSON:
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "order_date"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "CUST0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "order_value_inr"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "CUST0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "delivery_distance_km"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "CUST0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "promised_delivery_min"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "CUST0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "actual_delivery_min"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "CUST0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "restaurant_rating"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "CUST0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "customer_age"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "CUST0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "item_count"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "CUST0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "membership_level"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "CUST0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "city_tier"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "CUST0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "cuisine_category"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "CUST0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "payment_mode"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "CUST0001"
      }
    },
    {
      "type": "missing",
      "loc": [
        "body",
        "weather"
      ],
      "msg": "Field required",
      "input": {
        "customer_id": "CUST0001"
      }
    }
  ]
}
```

### `/triage`

**Valid request — HTTP 200, 44.682 ms**

Request JSON:
```json
{
  "text": "My order arrived late and I need help"
}
```
Response JSON:
```json
{
  "category": "late_delivery",
  "confidence": 0.6838581341479523
}
```

**Valid request — HTTP 200, 9.243 ms**

Request JSON:
```json
{
  "text": "The payment was deducted but failed"
}
```
Response JSON:
```json
{
  "category": "payment_failure",
  "confidence": 0.9454707660274626
}
```

**Invalid request — HTTP 422, 10.119 ms**

Request JSON:
```json
{
  "text": "   "
}
```
Response JSON:
```json
{
  "detail": "text must contain non-whitespace characters"
}
```

### `/ask`

**Valid request — HTTP 200, 1257.016 ms**

Request JSON:
```json
{
  "message": "My name is Aarav and I am from Pune.",
  "session_id": "api-demo"
}
```
Response JSON:
```json
{
  "answer": "Your name is Aarav.",
  "trace": [
    {
      "thought": "Classify the incoming ticket for routing context.",
      "action": "classify_ticket",
      "action_input": "My name is Aarav and I am from Pune.",
      "observation": {
        "category": "food_quality",
        "confidence": 0.21562264439930193
      }
    },
    {
      "thought": "Combine validated tool observations and session memory into a concise response.",
      "action": "observe",
      "action_input": {
        "tools": [],
        "turn_number": 1
      },
      "observation": "Your name is Aarav."
    }
  ]
}
```

**Valid request — HTTP 200, 136.724 ms**

Request JSON:
```json
{
  "message": "What city did I tell you I am from?",
  "session_id": "api-demo"
}
```
Response JSON:
```json
{
  "answer": "You told me you are from Pune.",
  "trace": [
    {
      "thought": "Classify the incoming ticket for routing context.",
      "action": "classify_ticket",
      "action_input": "What city did I tell you I am from?",
      "observation": {
        "category": "food_quality",
        "confidence": 0.21562264439930193
      }
    },
    {
      "thought": "Combine validated tool observations and session memory into a concise response.",
      "action": "observe",
      "action_input": {
        "tools": [],
        "turn_number": 2
      },
      "observation": "You told me you are from Pune."
    }
  ]
}
```

**Invalid request — HTTP 422, 15.528 ms**

Request JSON:
```json
{
  "message": " ",
  "session_id": "api-demo"
}
```
Response JSON:
```json
{
  "detail": "message must contain non-whitespace characters"
}
```

## Batch versus real-time risk prediction

The batch function checks up to its first 20 probabilities against individual predictions at absolute tolerance `1e-9` before writing the output CSV. It writes each probability and its threshold-based `risk_flag`.

- Individual: 100 calls took 7.884917 seconds; average 78.849 ms/order.
- Batch: 4000 orders took 1.751187 seconds; 0.438 ms/order including the agreement check.
- First-20 maximum absolute probability difference: 0 (limit 1e-9).
- Output: `data/processed/risk_predictions_batch.csv`.

Use real-time prediction when one order needs an immediate decision. Use batch prediction for scheduled scoring, monitoring, or analysis across many orders, where lower per-order overhead matters.
