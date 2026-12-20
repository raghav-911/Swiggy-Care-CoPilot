"""FastAPI contract checks using the local in-process ASGI client."""

import unittest

from fastapi.testclient import TestClient

from app import app, reset_sessions


class ApiTests(unittest.TestCase):
    def setUp(self):
        reset_sessions()
        self.client = TestClient(app)

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "model_version": "v2"})

    def test_triage_valid_and_invalid(self):
        valid = self.client.post("/triage", json={"text": "My delivery arrived late"})
        invalid = self.client.post("/triage", json={"text": "   "})
        self.assertEqual(valid.status_code, 200)
        self.assertIn("confidence", valid.json())
        self.assertEqual(invalid.status_code, 422)

    def test_ask_session_memory_and_validation(self):
        first = self.client.post("/ask", json={"message": "My name is Aarav.", "session_id": "test"})
        second = self.client.post("/ask", json={"message": "What is my name?", "session_id": "test"})
        invalid = self.client.post("/ask", json={"message": " ", "session_id": "test"})
        self.assertEqual(first.status_code, 200)
        self.assertEqual(second.status_code, 200)
        self.assertIn("Aarav", second.json()["answer"])
        self.assertEqual(invalid.status_code, 422)

    def test_predict_risk_valid_and_invalid(self):
        clean_order = {
            "customer_id": "CUST0001", "order_date": "2026-11-01", "order_value_inr": 350.0,
            "delivery_distance_km": 4.2, "promised_delivery_min": 35, "actual_delivery_min": 52,
            "restaurant_rating": 4.0, "customer_age": 29, "item_count": 2,
            "membership_level": "Silver", "city_tier": "Metro", "cuisine_category": "Indian",
            "payment_mode": "UPI", "weather": "Clear",
        }
        valid = self.client.post("/predict-risk", json=clean_order)
        invalid = self.client.post("/predict-risk", json={"customer_id": "CUST0001"})
        self.assertEqual(valid.status_code, 200)
        self.assertEqual(valid.json()["risk_threshold"], 0.2)
        self.assertEqual(invalid.status_code, 422)


if __name__ == "__main__":
    unittest.main()
