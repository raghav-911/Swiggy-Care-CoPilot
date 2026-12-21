"""Single-agent care copilot with explicit perception, reasoning, tools, and memory."""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.memory import Memory
from src.rag import answer as rag_answer
from src.text import classify_ticket
from src.tools import (check_delay_compensation, get_order_details,
                       predict_refund_risk, search_policy)

ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT / "docs"
ORDER_TOKEN = re.compile(r"\bORD\d+\b", flags=re.IGNORECASE)
VALID_ORDER_ID = re.compile(r"ORD\d{6}")


class CareSession:
    """One user session with its own conversation memory."""

    def __init__(self, session_id: str = "local") -> None:
        self.session_id = session_id
        self.memory = Memory()


def _memory_context(memory: Memory, recalled: list[dict[str, Any]]) -> str:
    """Build the tagged key-fact, bounded-buffer, and vector-recall context."""
    facts = memory.facts_view()
    recalled_view = "\n".join(
        f"Turn {item['turn_number']} (similarity {item['similarity']:.4f}): {item['text']}"
        for item in recalled
    ) or "No relevant past turns recalled."
    return (
        "Key facts: "
        f"customer_name={facts.get('customer_name', 'unknown')}; "
        f"city={facts.get('city', 'unknown')}; "
        f"last_order_id={facts.get('last_order_id', 'unknown')}\n"
        "Conversation buffer view:\n" + (memory.history_for_prompt() or "(empty)") +
        "\nRecalled turns:\n" + recalled_view
    )


def _trace(thought: str, action: str, action_input: Any, observation: Any) -> dict[str, Any]:
    """Create one trace entry with the required fields."""
    return {"thought": thought, "action": action, "action_input": action_input,
            "observation": observation}


def _is_policy_question(message: str) -> bool:
    """Use explicit vocabulary rules to identify handbook questions."""
    text = message.lower()
    markers = ("policy", "compensation", "compensate", "refund", "missing item",
               "food quality", "poor quality", "charged twice", "payment failed",
               "money back", "report", "how long", "how soon", "business days", "coupon",
               "promo code", "mobile number", "gold", "delivery fee", "free delivery",
               "freezing", "freeze", "cancellation fee", "cancel", "cash on delivery",
               "cod", "unresolved", "escalat")
    return any(marker in text for marker in markers)


def _is_lateness_question(message: str) -> bool:
    """Check order-lateness intent independently from the ticket classifier output."""
    text = message.lower()
    return any(term in text for term in ("late", "lateness", "delay", "delayed", "compensation", "compensate", "wait"))


def _is_risk_question(message: str) -> bool:
    """Check refund-risk prediction intent."""
    text = message.lower()
    return "risk" in text or "probability" in text or "likely to refund" in text


def _is_fact_question(message: str) -> bool:
    """Check whether the user asks for a remembered name, city, or order ID."""
    text = message.lower()
    return any(term in text for term in ("what city", "which city", "my name", "what was my name",
                                         "order id", "what was my late order", "what issue did i mention",
                                         "what did i say", "what did i mention", "which order i complained",
                                         "what did i ask earlier", "changing my number"))


def run_agent(message: str, session: CareSession) -> dict[str, Any]:
    """Run the local agent loop and return its answer, trace, tools, and memory stats."""
    raw_text = message if isinstance(message, str) else ""
    memory = session.memory
    recalled = memory.recall(raw_text, k=2) if raw_text.strip() else []
    turn_number = memory.add_user(raw_text)
    text = raw_text.strip()
    trace: list[dict[str, Any]] = []
    tool_calls: list[str] = []

    if not text:
        response = "Please send a question or an order ID so I can help."
        trace.append(_trace("The message is empty, so no tool is appropriate.", "none", "", response))
        memory.add_ai(response)
        return _result(response, trace, tool_calls, None, recalled, memory, turn_number)

    category, confidence = classify_ticket(text)
    trace.append(_trace("Classify the incoming ticket for routing context.", "classify_ticket",
                        text, {"category": category, "confidence": confidence}))
    order_tokens = ORDER_TOKEN.findall(text.upper())
    explicit_order_id = order_tokens[-1] if order_tokens else None
    malformed = bool(explicit_order_id and not VALID_ORDER_ID.fullmatch(explicit_order_id))
    if malformed:
        response = "I couldn't validate that order ID. Please use ORD followed by six digits."
        trace.append(_trace("Reject the malformed order ID before calling any order tool.", "none",
                            explicit_order_id, response))
        memory.add_ai(response)
        return _result(response, trace, tool_calls, category, recalled, memory, turn_number)

    facts = memory.facts_view()
    # Fact questions should read durable memory instead of interpreting "late order"
    # as a request to recheck the last order.
    fact_lookup = _is_fact_question(text) and not explicit_order_id
    selected_order_id = explicit_order_id
    if (not selected_order_id and not fact_lookup and _is_lateness_question(text)
            and facts.get("last_order_id", "unknown") != "unknown"):
        selected_order_id = facts.get("last_order_id", "unknown")

    order_details: dict[str, Any] | None = None
    if selected_order_id:
        order_details = get_order_details(selected_order_id)
        tool_calls.append("get_order_details")
        trace.append(_trace("A well-formed order ID requires one order lookup.", "get_order_details",
                            selected_order_id, order_details))
        if order_details.get("error"):
            response = "I couldn't find that order. Please check the ID and try again."
            memory.add_ai(response)
            return _result(response, trace, tool_calls, category, recalled, memory, turn_number)

    memory_text = _memory_context(memory, recalled)
    policy_answer: str | None = None
    compensation: dict[str, Any] | None = None
    risk: dict[str, Any] | None = None

    if order_details and (_is_lateness_question(text) or "status" in text.lower()):
        compensation = check_delay_compensation(selected_order_id)
        tool_calls.append("check_delay_compensation")
        trace.append(_trace("The message concerns lateness, so check P01 regardless of ticket category.",
                            "check_delay_compensation", selected_order_id, compensation))
        policy_query = f"What P01 compensation applies to a delivery delay of {compensation['delay_min']} minutes?"
        policy_results = search_policy(policy_query)
        tool_calls.append("search_policy")
        trace.append(_trace("Retrieve the supporting compensation policy.", "search_policy", policy_query,
                            [{"policy_id": item["policy_id"], "score": item["score"]}
                             for item in policy_results]))
        policy_answer = rag_answer(policy_query, memory_text)

    if order_details and _is_risk_question(text):
        risk = predict_refund_risk(selected_order_id)
        tool_calls.append("predict_refund_risk")
        trace.append(_trace("The user asks for refund risk, so run the Part B model.",
                            "predict_refund_risk", selected_order_id, risk))

    if not order_details and not fact_lookup and _is_policy_question(text):
        policy_results = search_policy(text)
        tool_calls.append("search_policy")
        trace.append(_trace("The message asks about a handbook rule, so retrieve policy chunks.",
                            "search_policy", text,
                            [{"policy_id": item["policy_id"], "score": item["score"]}
                             for item in policy_results]))
        policy_answer = rag_answer(text, memory_text)

    if order_details and not _is_lateness_question(text) and not risk:
        response = (f"Order {order_details['order_id']} is listed in {order_details['city']} with "
                    f"{order_details['payment_mode']} payment. Its delivery delay was {order_details['delay_min']} minutes.")
    else:
        parts = []
        if compensation:
            parts.append(f"Order {selected_order_id} was delayed by {compensation['delay_min']} minutes. "
                         f"The P01 compensation is INR {compensation['compensation_inr']}.")
        if risk:
            parts.append(f"The refund-risk probability is {risk['risk_probability']:.4f}; "
                         f"the risk flag is {risk['risk_flag']} at threshold {risk['risk_threshold']:.2f}.")
        if policy_answer:
            parts.append(policy_answer)
        if not parts and fact_lookup:
            parts.append(_remembered_fact_answer(text, facts, recalled))
        if not parts:
            parts.append("I can help with an order lookup or a question about the care policies.")
        response = " ".join(parts)

    trace.append(_trace("Combine validated tool observations and session memory into a concise response.",
                        "observe", {"tools": tool_calls, "turn_number": turn_number}, response))
    memory.add_ai(response)
    return _result(response, trace, tool_calls, category, recalled, memory, turn_number)


def _remembered_fact_answer(message: str, facts: dict[str, str], recalled: list[dict[str, Any]]) -> str:
    """Answer a direct key-fact question or quote the closest recalled turn."""
    text = message.lower()
    if "city" in text:
        city = facts.get("city", "unknown")
        return f"You told me you are from {city}." if city != "unknown" else "You haven't told me your city yet."
    if "name" in text:
        name = facts.get("customer_name", "unknown")
        if "order id" in text or "late order" in text or "which order" in text or "order i complained" in text:
            order_id = facts.get("last_order_id", "unknown")
            return f"Your last mentioned order ID is {order_id}; your name is {name}."
        return f"Your name is {name}." if name != "unknown" else "You haven't told me your name yet."
    if "order id" in text or "late order" in text or "which order" in text or "order i complained" in text:
        order_id = facts.get("last_order_id", "unknown")
        name = facts.get("customer_name", "unknown")
        return f"Your last mentioned order ID is {order_id}; your name is {name}."
    if recalled:
        best = recalled[0]
        return f"You mentioned: {best['text']} (recalled from turn {best['turn_number']})."
    return "I couldn't find that detail in the conversation so far."


def _result(response: str, trace: list[dict[str, Any]], tool_calls: list[str],
            category: str | None, recalled: list[dict[str, Any]], memory: Memory,
            turn_number: int) -> dict[str, Any]:
    """Assemble a response and the evidence required by the scripted report."""
    return {
        "answer": response,
        "trace": trace,
        "tools_called": tool_calls,
        "category": category,
        "recalled_turns": recalled,
        "memory_stats": {
            "turn_number": turn_number,
            "buffer_tokens": memory.history_token_count(),
            "all_buffer_tokens": memory.buffer_token_count(),
            "older_turns_dropped": memory.older_turns_dropped(),
        },
    }


SCRIPTED_TURNS = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]

SCENARIOS = [
    {"name": "104-minute delay", "message": "ORD000266 was delivered so late, what do I get?",
     "compensation_inr": 100, "tools": ["get_order_details", "check_delay_compensation", "search_policy"]},
    {"name": "58-minute delay", "message": "Order ORD000047 arrived late",
     "compensation_inr": 50, "tools": ["get_order_details", "check_delay_compensation", "search_policy"]},
    {"name": "30-minute delay", "message": "ORD000009 reached after a long wait",
     "compensation_inr": 50, "tools": ["get_order_details", "check_delay_compensation", "search_policy"]},
    {"name": "29-minute delay", "message": "ORD000001 was a bit late",
     "compensation_inr": 0, "tools": ["get_order_details", "check_delay_compensation", "search_policy"]},
    {"name": "8-minute status lookup", "message": "ORD000002 was fine, just checking the status",
     "compensation_inr": 0, "tools": ["get_order_details", "check_delay_compensation", "search_policy"]},
    {"name": "Unknown order ID", "message": "ORD999999 never reached me",
     "compensation_inr": None, "tools": ["get_order_details"]},
    {"name": "Malformed order ID", "message": "Where is ORD00026?",
     "compensation_inr": None, "tools": []},
    {"name": "Card refund timeline", "message": "How long does a card refund take?",
     "compensation_inr": None, "tools": ["search_policy"]},
]


def run_scripted_conversation() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the authored 12-turn session and eight tool scenarios, writing a report."""
    session = CareSession("scripted-evaluation")
    turns = []
    for index, message in enumerate(SCRIPTED_TURNS, start=1):
        result = run_agent(message, session)
        turns.append({"turn": index, "message": message, **result})
    scenario_results = []
    for scenario in SCENARIOS:
        result = run_agent(scenario["message"], CareSession(f"scenario-{scenario['name']}"))
        compensation = next((entry["observation"] for entry in result["trace"]
                             if entry["action"] == "check_delay_compensation"), None)
        actual_compensation = compensation["compensation_inr"] if compensation else None
        scenario_results.append({**scenario, "actual_compensation_inr": actual_compensation,
                                 "actual_tools": result["tools_called"], "answer": result["answer"],
                                 "passed": actual_compensation == scenario["compensation_inr"]
                                 and result["tools_called"] == scenario["tools"]})
    _write_agent_report(turns, scenario_results)
    return turns, scenario_results


def _write_agent_report(turns: list[dict[str, Any]], scenarios: list[dict[str, Any]]) -> None:
    """Write actual scripted turn outputs, tool traces, memory behavior, and scenarios."""
    lines = ["# Care agent, tools, and memory — Part E", "", "## Tool-selection rules", "",
             "1. Empty or whitespace-only messages are politely refused without calling tools.",
             "2. A malformed `ORD` token is rejected before any order tool is called.",
             "3. A well-formed order ID always calls `get_order_details` first; if it does not exist, the agent stops after that single lookup and politely refuses.",
             "4. A lateness or compensation request calls `check_delay_compensation` regardless of ticket classifier category, then searches policy P01 for a citation.",
             "5. A refund-risk request with a valid order ID also calls `predict_refund_risk`.",
             "6. A policy question without an order ID calls `search_policy` and uses the Part D answer path.",
             "7. Direct name, city, order-ID, and recalled-turn questions use conversation memory; stored key facts remain available after old buffer lines leave the prompt window.",
             "", "## Scripted 12-turn conversation", "",
             "| Turn | User message | Agent answer | Tools called | Buffer tokens | Older turns dropped? | Recalled turns |", "|---:|---|---|---|---:|---|---|"]
    for turn in turns:
        recall_text = "; ".join(f"turn {item['turn_number']} (similarity {item['similarity']:.4f})"
                                 for item in turn["recalled_turns"]) or "none"
        lines.append(f"| {turn['turn']} | {turn['message']} | {turn['answer']} | "
                     f"{', '.join(turn['tools_called']) or 'none'} | {turn['memory_stats']['buffer_tokens']} | "
                     f"{turn['memory_stats']['older_turns_dropped']} | {recall_text} |")
    turn3 = turns[2]
    turn11 = turns[10]
    turn12 = turns[11]
    turn12_recalled = next((item for item in turn12["recalled_turns"] if item["turn_number"] == 6), None)
    lines += ["", "Turn 3 check: delay 104 minutes and compensation INR 100 are included in the answer: "
              f"**{'yes' if '104 minutes' in turn3['answer'] and 'INR 100' in turn3['answer'] else 'no'}**.",
              f"Turn 11 recovered ORD000266 and Aarav: **{'yes' if 'ORD000266' in turn11['answer'] and 'Aarav' in turn11['answer'] else 'no'}**; older buffer messages were dropped: **{turn11['memory_stats']['older_turns_dropped']}**.",
              f"Turn 12 recalled turn 6: **{'yes' if turn12_recalled else 'no'}**" +
              (f" at similarity {turn12_recalled['similarity']:.6f}." if turn12_recalled else "."),
              "", "## Eight scenario checks", "",
              "| Scenario | Expected compensation (INR) | Actual compensation (INR) | Expected tools | Actual tools | Passed? |", "|---|---:|---:|---|---|---|"]
    for scenario in scenarios:
        expected = scenario["compensation_inr"] if scenario["compensation_inr"] is not None else "—"
        actual = scenario["actual_compensation_inr"] if scenario["actual_compensation_inr"] is not None else "—"
        lines.append(f"| {scenario['name']} | {expected} | {actual} | {', '.join(scenario['tools']) or 'none'} | "
                     f"{', '.join(scenario['actual_tools']) or 'none'} | {scenario['passed']} |")
    lines += ["", "## One agent versus multiple agents", "",
              "A single agent is adequate because the project has a short, fixed tool set and one conversation state.",
              "Explicit rules make order, compensation, risk, and policy tool selection easy to audit.",
              "One memory object keeps customer facts and recalled turns consistent across the support flow.",
              "A single loop avoids coordination overhead for this synthetic local workload.",
              "Multiple agents could help if independent teams handled orders, policies, refunds, and fraud reviews.",
              "An order specialist could send verified order facts and delay minutes to a policy specialist.",
              "A policy specialist could return cited rules and an uncertainty score to a response planner.",
              "A supervisor agent could compare the evidence, preserve the shared session ID, and decide when a human review is needed."]
    (DOCS_DIR / "agent_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    conversation, scenarios = run_scripted_conversation()
    print(f"turns={len(conversation)}; scenarios_passed={sum(row['passed'] for row in scenarios)}/{len(scenarios)}")
