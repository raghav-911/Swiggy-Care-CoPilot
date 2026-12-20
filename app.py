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
app = FastAPI(title="Swiggy Care Copilot", version="1.0.0")
_sessions: dict[str, CareSession] = {}
_sessions_lock = RLock()
_tickets_lock = RLock()


class CleanOrderRequest(BaseModel):
    """Fields required by the saved order-risk model."""

    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(min_length=1)
    order_date: str
    order_value_inr: float = Field(ge=0)
    delivery_distance_km: float = Field(ge=0)
    promised_delivery_min: int = Field(ge=0)
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: float = Field(ge=0, le=5)
    customer_age: float = Field(ge=18, le=100)
    item_count: int = Field(ge=1)
    membership_level: str
    city_tier: str
    cuisine_category: str
    payment_mode: str
    weather: str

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
    return DEMO_HTML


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


DEMO_HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Swiggy Care Copilot — Local Demo</title>
<style>
:root{font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif;color:#202124;background:#f4f5f7;font-synthesis:none}*{box-sizing:border-box}body{margin:0}.top{height:68px;background:#fff;border-bottom:1px solid #e6e8eb;display:flex;align-items:center;justify-content:space-between;padding:0 max(24px,calc((100vw - 1180px)/2))}.brand{display:flex;gap:11px;align-items:center;font-weight:750;letter-spacing:-.03em}.mark{width:34px;height:34px;border-radius:11px;background:#fc8019;color:#fff;display:grid;place-items:center;font-size:18px}.local{font-size:12px;color:#48604c;background:#edf7ed;border:1px solid #cee7cf;padding:7px 11px;border-radius:99px}.shell{max-width:1180px;margin:36px auto;padding:0 24px}.intro{margin:0 0 24px;display:flex;justify-content:space-between;align-items:end}.eyebrow{font-size:11px;font-weight:750;letter-spacing:.12em;color:#fc8019;text-transform:uppercase}.intro h1{font-size:32px;letter-spacing:-.05em;margin:8px 0 7px}.intro p{margin:0;color:#687078;font-size:14px}.layout{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(290px,.85fr);gap:18px}.card{background:#fff;border:1px solid #e6e8eb;border-radius:17px;box-shadow:0 5px 20px #15212b08}.chat{height:610px;display:flex;flex-direction:column;overflow:hidden}.card-head{height:65px;flex:none;display:flex;align-items:center;justify-content:space-between;padding:0 19px;border-bottom:1px solid #edf0f2}.head-title{font-size:14px;font-weight:700}.sub{font-size:11px;color:#858b92;margin-top:3px}.agent-state{color:#397245;font-size:11px}.feed{padding:20px;flex:1;overflow:auto;background:linear-gradient(#fff,#fcfcfd)}.bubble{max-width:82%;padding:12px 14px;margin:0 0 12px;border-radius:14px;font-size:13px;line-height:1.55;white-space:pre-wrap}.bot{background:#f1f3f5;border-top-left-radius:5px}.user{background:#fff0e3;margin-left:auto;border-top-right-radius:5px}.composer{border-top:1px solid #edf0f2;padding:14px}.chips{display:flex;gap:7px;flex-wrap:wrap;margin-bottom:10px}.chip{border:1px solid #e5e8eb;background:#fff;border-radius:99px;color:#535a61;padding:6px 10px;font-size:11px;cursor:pointer}.chip:hover{border-color:#fc8019;color:#bd5200}.sendrow{display:flex;gap:9px}.sendrow input,.ticket-form textarea{width:100%;border:1px solid #dfe3e6;border-radius:10px;padding:12px;font:inherit;font-size:13px;outline:none}.sendrow input:focus,.ticket-form textarea:focus{border-color:#fc8019}.button{border:0;border-radius:10px;background:#fc8019;color:white;padding:0 18px;font-weight:700;cursor:pointer;white-space:nowrap}.button:disabled{opacity:.55;cursor:wait}.side{display:flex;flex-direction:column;gap:18px}.ticket-card{padding:19px}.ticket-title{font-size:16px;font-weight:740;letter-spacing:-.025em}.ticket-desc{font-size:12px;color:#747b82;line-height:1.55;margin:7px 0 17px}.ticket-form textarea{height:124px;resize:vertical}.ticket-form .button{height:42px;width:100%;margin-top:10px}.result{display:none;border:1px solid #d8eadb;background:#f4fbf4;border-radius:11px;padding:12px;margin-top:13px;font-size:12px;line-height:1.6}.result strong{color:#245d30}.demo-note{padding:16px 18px}.demo-note h3{font-size:13px;margin:0 0 8px}.demo-note p{font-size:12px;line-height:1.6;color:#717880;margin:0}.fine{font-size:10px;color:#90969c;margin-top:10px}@media(max-width:800px){.shell{margin:24px auto}.intro{display:block}.layout{grid-template-columns:1fr}.chat{height:560px}.intro h1{font-size:27px}}
</style></head>
<body><header class="top"><div class="brand"><div class="mark">S</div><span>Care Copilot</span></div><div class="local">● Local demo · synthetic project data</div></header>
<main class="shell"><section class="intro"><div><div class="eyebrow">Customer care, assisted</div><h1>How can we help today?</h1><p>Ask about an order or policy, or open a ticket for a care specialist.</p></div></section>
<div class="layout"><section class="card chat"><div class="card-head"><div><div class="head-title">Care assistant</div><div class="sub">Policies · orders · conversation memory</div></div><div class="agent-state">● Ready</div></div><div id="feed" class="feed"><div class="bubble bot">Hi! I can check an order, explain a care policy, or help you open a support ticket. Try one of the examples below.</div></div><div class="composer"><div class="chips"><button class="chip" data-prompt="My order ORD000266 arrived late. Please check the delay and compensation.">Late order · ORD000266</button><button class="chip" data-prompt="How long does an approved refund take?">Refund timing</button><button class="chip" data-prompt="What is the food quality policy?">Food quality policy</button></div><form id="chat-form" class="sendrow"><input id="message" autocomplete="off" placeholder="Ask a question or enter an order ID…" required><button class="button">Send</button></form></div></section>
<aside class="side"><section class="card ticket-card"><div class="ticket-title">Open a support ticket</div><p class="ticket-desc">Describe the issue. The local triage model will categorize it and create an open ticket record with a reference ID.</p><form id="ticket-form" class="ticket-form"><textarea id="ticket-text" placeholder="For example: My order was missing an item…" required minlength="4"></textarea><button class="button">Create ticket</button></form><div id="ticket-result" class="result" role="status"></div><div class="fine">Ticket is saved locally in the project’s processed data folder.</div></section>
<section class="card demo-note"><h3>What this demo runs</h3><p>Local ticket classifier · MiniLM policy retrieval · order and compensation tools · session memory. No external LLM or paid service.</p></section></aside></div></main>
<script>
const sessionKey='swiggy-care-demo-session';let sessionId=localStorage.getItem(sessionKey);if(!sessionId){sessionId='demo-'+crypto.randomUUID();localStorage.setItem(sessionKey,sessionId)}
const feed=document.getElementById('feed');function bubble(text,kind){const el=document.createElement('div');el.className='bubble '+kind;el.textContent=text;feed.appendChild(el);feed.scrollTop=feed.scrollHeight}
async function sendMessage(text){if(!text.trim())return;bubble(text,'user');document.getElementById('message').value='';try{const r=await fetch('/ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({message:text,session_id:sessionId})});const data=await r.json();if(!r.ok)throw new Error(data.detail||'Request failed');bubble(data.answer,'bot')}catch(e){bubble('Could not reach the local copilot: '+e.message,'bot')}}
document.getElementById('chat-form').addEventListener('submit',e=>{e.preventDefault();sendMessage(document.getElementById('message').value)});document.querySelectorAll('[data-prompt]').forEach(b=>b.addEventListener('click',()=>sendMessage(b.dataset.prompt)));
document.getElementById('ticket-form').addEventListener('submit',async e=>{e.preventDefault();const button=e.currentTarget.querySelector('button');const result=document.getElementById('ticket-result');button.disabled=true;result.style.display='block';result.textContent='Creating ticket…';try{const r=await fetch('/tickets',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({text:document.getElementById('ticket-text').value,session_id:sessionId})});const data=await r.json();if(!r.ok)throw new Error(data.detail||'Request failed');result.innerHTML='<strong>Ticket opened · '+data.ticket_id+'</strong><br>Category: '+data.category.replaceAll('_',' ')+'<br>Confidence: '+(data.confidence*100).toFixed(1)+'%<br>Status: '+data.status;document.getElementById('ticket-text').value=''}catch(err){result.textContent='Could not create ticket: '+err.message}finally{button.disabled=false}});
</script></body></html>'''
