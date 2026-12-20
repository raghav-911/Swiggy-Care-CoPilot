"""Local order, compensation, risk, and policy tools for the care agent."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ROOT = Path(__file__).resolve().parents[1]
ORDERS_PATH = ROOT / "data" / "processed" / "orders_clean.csv"
ORDER_ID_PATTERN = re.compile(r"^ORD\d{6}$")


@lru_cache(maxsize=1)
def _load_orders() -> pd.DataFrame:
    """Read the cleaned order table once per process."""
    return pd.read_csv(ORDERS_PATH)


def _find_order(order_id: str) -> tuple[pd.Series | None, dict[str, str] | None]:
    """Validate an order ID and return its row or a structured error."""
    if not isinstance(order_id, str) or not ORDER_ID_PATTERN.fullmatch(order_id):
        return None, {"error": "malformed_order_id", "message": "Order ID must be ORD followed by exactly six digits."}
    rows = _load_orders()
    match = rows.loc[rows["order_id"].eq(order_id)]
    if match.empty:
        return None, {"error": "order_not_found", "message": f"No order was found for {order_id}."}
    return match.iloc[0], None


def get_order_details(order_id: str) -> dict[str, Any]:
    """Return validated order details, including delivery delay and INR value."""
    row, error = _find_order(order_id)
    if error:
        return error
    assert row is not None
    delay = int(row["actual_delivery_min"] - row["promised_delivery_min"])
    return {
        "order_id": str(row["order_id"]), "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_delivery_min": int(row["promised_delivery_min"]),
        "actual_delivery_min": int(row["actual_delivery_min"]),
        "delay_min": delay, "order_value_inr": float(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> dict[str, Any]:
    """Apply P01: under 30 minutes INR 0; 30–59 INR 50; 60+ INR 100."""
    row, error = _find_order(order_id)
    if error:
        return error
    assert row is not None
    delay = max(0, int(row["actual_delivery_min"] - row["promised_delivery_min"]))
    compensation = 0 if delay < 30 else 50 if delay < 60 else 100
    return {"order_id": order_id, "delay_min": delay, "compensation_inr": compensation, "policy_id": "P01"}


def predict_refund_risk(order_id: str) -> dict[str, Any]:
    """Return the Part B refund probability and threshold-based risk flag."""
    row, error = _find_order(order_id)
    if error:
        return error
    assert row is not None
    probability = predict_one(row.to_dict(), version="v2")
    return {"order_id": order_id, "risk_probability": probability,
            "risk_threshold": RISK_THRESHOLD, "risk_flag": bool(probability >= RISK_THRESHOLD)}


def search_policy(query: str) -> list[dict[str, Any]]:
    """Return the three highest-ranked local handbook chunks for a query."""
    return retrieve(query, k=3, method="section")
