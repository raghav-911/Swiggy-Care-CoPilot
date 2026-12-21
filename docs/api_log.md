# API and prediction performance log — Part F

## Local server

Startup command: `.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8000` from the repository root. The sandbox does not permit a separate process to connect to its localhost server, so the request/response pairs below were captured with FastAPI TestClient against the same ASGI application. They are real endpoint invocations and timings, but do not include TCP/network latency. Before submission, replace or supplement these with HTTP calls made from the user's PowerShell session.

## Endpoint request and response examples

### `/predict-risk`

Request 1 (HTTP 200, 189.677 ms): `{"order_id":"ORD001627","customer_id":"C0878","order_date":"2026-03-16","order_hour":22,"city":"Mumbai","city_tier":"Metro","cuisine_category":"Biryani","membership_level":"Silver","payment_mode":"UPI","weather":"Clear","items_count":4,"order_value_inr":864,"delivery_distance_km":3.0,"promised_eta_min":33,"actual_delivery_min":57,"restaurant_rating":3.4,"customer_age":29.0,"customer_tenure_days":654,"orders_last_90d":4,"avg_order_value_inr":766,"is_high_value_order":true}`

Response: `{"risk_probability":0.22947591543197632,"risk_threshold":0.2,"risk_flag":true}`

Request 2 (HTTP 200, 33.391 ms): `{"order_id":"ORD001259","customer_id":"C0788","order_date":"2026-06-17","order_hour":14,"city":"Jaipur","city_tier":"Tier-2","cuisine_category":"North Indian","membership_level":"Gold","payment_mode":"UPI","weather":"Clear","items_count":4,"order_value_inr":276,"delivery_distance_km":6.5,"promised_eta_min":44,"actual_delivery_min":55,"restaurant_rating":4.1,"customer_age":21.0,"customer_tenure_days":633,"orders_last_90d":21,"avg_order_value_inr":337,"is_high_value_order":false}`

Response: `{"risk_probability":0.05198075249791145,"risk_threshold":0.2,"risk_flag":false}`

Invalid request 3 (HTTP 422, 4.559 ms): `{"customer_id":"x"}`

Response: `{"detail":[{"type":"missing","loc":["body","order_id"],"msg":"Field required"}]}` (FastAPI also reports the other missing required fields.)

### `/triage`

Request 1 (HTTP 200, 444.869 ms): `{"text":"My food arrived cold and spilled"}`

Response: `{"category":"food_quality","confidence":0.9801602959632874}`

Request 2 (HTTP 200, 213.638 ms): `{"text":"My UPI payment failed"}`

Response: `{"category":"payment_failure","confidence":0.9766585230827332}`

Invalid request 3 (HTTP 422, 5.769 ms): `{"text":" "}`

Response: `{"detail":"text must contain non-whitespace characters"}`

### `/ask`

Request 1 (HTTP 200, 377.620 ms): `{"message":"My name is Aarav from Pune.","session_id":"log"}`

Response: `{"answer":"Your name is Aarav.","trace":[...]}`

Request 2 (HTTP 200, 251.213 ms): `{"message":"What city am I from?","session_id":"log"}`

Response: `{"answer":"You told me you are from Pune.","trace":[...]}`

Invalid request 3 (HTTP 422, 5.828 ms): `{"message":" ","session_id":"log"}`

Response: `{"detail":"message must contain non-whitespace characters"}`

## Batch versus real-time risk prediction

On the local environment, 100 `predict_one` calls took 4.130706 seconds (41.307 ms per order). `predict_batch` scored 4,000 orders in 0.441619 seconds (0.1104 ms per order), including the required first-20 agreement check. The output is `data/processed/risk_predictions_batch.csv`; batch and individual probabilities matched within the `1e-9` check.

Use `predict_one` for an immediate score during a live support flow. Use `predict_batch` for a scheduled list of orders to review, monitoring, or analysis where many records can be scored together.


