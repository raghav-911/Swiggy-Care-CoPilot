"""FastAPI contract checks using the local in-process ASGI client."""

import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import app as api
from app import app, reset_sessions


class ApiTests(unittest.TestCase):
    def setUp(self):
        reset_sessions()
        self.client = TestClient(app)

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok", "model_version": "v2"})

    def test_demo_page_and_ticket_creation(self):
        page = self.client.get("/")
        self.assertEqual(page.status_code, 200)
        self.assertIn("Raise a support ticket", page.text)
        self.assertIn("Chat with care", page.text)
        self.assertIn("theme-toggle", page.text)
        self.assertIn("swiggy-care-theme", page.text)
        with tempfile.TemporaryDirectory() as temp_dir:
            ticket_file = Path(temp_dir) / "raised_tickets.jsonl"
            with patch.object(api, "TICKET_LOG_PATH", ticket_file):
                response = self.client.post("/tickets", json={
                    "text": "My delivery arrived late and I need support.",
                    "session_id": "ticket-test",
                })
                invalid = self.client.post("/tickets", json={"text": "  "})
            self.assertEqual(response.status_code, 201)
            ticket = response.json()
            self.assertEqual(ticket["status"], "open")
            self.assertTrue(ticket["ticket_id"].startswith("TKT-"))
            self.assertTrue(ticket_file.is_file())
            stored = json.loads(ticket_file.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(stored["ticket_id"], ticket["ticket_id"])
            self.assertEqual(invalid.status_code, 422)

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
            "customer_id": "CUST00001", "order_id": "ORD000266", "order_date": "2026-11-01",
            "order_hour": 19, "city": "Pune", "city_tier": "Metro", "cuisine_category": "Indian",
            "membership_level": "Gold", "payment_mode": "UPI", "weather": "Clear", "items_count": 2,
            "order_value_inr": 350.0, "delivery_distance_km": 4.2, "promised_eta_min": 30,
            "actual_delivery_min": 134, "restaurant_rating": 4.0, "customer_age": 29,
            "customer_tenure_days": 100, "orders_last_90d": 10, "avg_order_value_inr": 350.0,
            "is_high_value_order": False,
        }
        valid = self.client.post("/predict-risk", json=clean_order)
        invalid = self.client.post("/predict-risk", json={"customer_id": "CUST0001"})
        self.assertEqual(valid.status_code, 200)
        self.assertEqual(valid.json()["risk_threshold"], 0.2)
        self.assertEqual(invalid.status_code, 422)


if __name__ == "__main__":
    unittest.main()
