"""Local FastAPI interface for the Swiggy Care Copilot."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import CareSession, run_agent
from src.predict import RISK_THRESHOLD, predict_one
from src.text import classify_ticket

MODEL_VERSION = "v2"
ROOT = Path(__file__).resolve().parent
TICKET_LOG_PATH = ROOT / "data" / "processed" / "raised_tickets.jsonl"
DEMO_PAGE_PATH = ROOT / "web" / "index.html"
app = FastAPI(title="Swiggy Care Copilot", version="1.0.0")
_sessions: dict[str, CareSession] = {}
_sessions_lock = RLock()
_tickets_lock = RLock()


class CleanOrderRequest(BaseModel):
    """Fields required by the saved order-risk model."""

    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1)
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    order_date: str
    order_hour: int = Field(ge=0, le=23)
    city: str
    city_tier: str
    cuisine_category: str
    membership_level: str
    payment_mode: str
    weather: str
    items_count: int = Field(ge=1)
    order_value_inr: float = Field(ge=0)
    delivery_distance_km: float = Field(ge=0)
    promised_eta_min: int = Field(ge=0)
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=18, le=100)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(ge=0)
    is_high_value_order: bool

    @field_validator("order_date")
    @classmethod
    def validate_order_date(cls, value: str) -> str:
        """Require the project's explicit YYYY-MM-DD date format."""
        from datetime import datetime

        try:
            datetime.strptime(value, "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError("order_date must use YYYY-MM-DD") from exc
        return value


class TriageRequest(BaseModel):
    """Ticket text for category prediction."""

    text: str = Field(min_length=1, max_length=10_000)


class AskRequest(BaseModel):
    """User message and isolated memory session key."""

    message: str = Field(min_length=1, max_length=10_000)
    session_id: str = Field(min_length=1, max_length=128)


class TicketRequest(BaseModel):
    """Customer issue to classify and open as a local demo ticket."""

    text: str = Field(min_length=4, max_length=10_000)
    session_id: str = Field(default="demo", min_length=1, max_length=128)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo_page() -> str:
    """Serve the self-contained local chat and ticket demo."""
    return DEMO_PAGE_PATH.read_text(encoding="utf-8")


@app.get("/health")
def health() -> dict[str, str]:
    """Report process health and the active risk model version."""
    return {"status": "ok", "model_version": MODEL_VERSION}


@app.post("/predict-risk")
def predict_risk(request: CleanOrderRequest) -> dict[str, Any]:
    """Predict refund probability for one cleaned order."""
    try:
        probability = predict_one(request.model_dump(), version=MODEL_VERSION)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"risk_probability": probability, "risk_threshold": RISK_THRESHOLD,
            "risk_flag": bool(probability >= RISK_THRESHOLD)}


@app.post("/triage")
def triage(request: TriageRequest) -> dict[str, Any]:
    """Classify a support ticket and return its confidence."""
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="text must contain non-whitespace characters")
    category, confidence = classify_ticket(request.text)
    return {"category": category, "confidence": confidence}


@app.post("/ask")
def ask(request: AskRequest) -> dict[str, Any]:
    """Run the care agent with memory isolated by session ID."""
    if not request.message.strip():
        raise HTTPException(status_code=422, detail="message must contain non-whitespace characters")
    with _sessions_lock:
        session = _sessions.setdefault(request.session_id, CareSession(request.session_id))
    result = run_agent(request.message, session)
    return {"answer": result["answer"], "trace": result["trace"]}


@app.post("/tickets", status_code=201)
def create_ticket(request: TicketRequest) -> dict[str, Any]:
    """Classify an issue and append a durable open-ticket record locally."""
    if not request.text.strip():
        raise HTTPException(status_code=422, detail="text must contain non-whitespace characters")
    try:
        category, confidence = classify_ticket(request.text)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="Ticket model is unavailable") from exc
    ticket = {
        "ticket_id": f"TKT-{uuid.uuid4().hex[:10].upper()}",
        "session_id": request.session_id,
        "text": request.text.strip(),
        "category": category,
        "confidence": confidence,
        "status": "open",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    with _tickets_lock:
        TICKET_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with TICKET_LOG_PATH.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(ticket, ensure_ascii=False) + "\n")
    return ticket


def reset_sessions() -> None:
    """Clear in-process sessions for deterministic local tests."""
    with _sessions_lock:
        _sessions.clear()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
