"""Conversation buffer, key facts, vector recall, and bounded prompt history."""

from __future__ import annotations

import re
from typing import Any

import numpy as np

from src.rag import _load_embedder, cosine_sim

MAX_CONTEXT_TOKENS = 150


class Memory:
    """Store every turn, three durable facts, and one MiniLM vector per user turn."""

    def __init__(self) -> None:
        self.buffer: list[dict[str, str]] = []
        self.key_facts: dict[str, str | None] = {
            "customer_name": None,
            "city": None,
            "last_order_id": None,
        }
        self.vector_memory: list[dict[str, Any]] = []

    def add_user(self, text: str) -> int:
        """Append a user turn, update recognized facts, and store its embedding."""
        turn_number = len(self.vector_memory) + 1
        self.buffer.append({"role": "user", "text": text})
        self._extract_facts(text)
        embedding = _load_embedder().encode([text or " "], convert_to_numpy=True,
                                            show_progress_bar=False)[0].astype("float32")
        self.vector_memory.append({"turn_number": turn_number, "text": text, "embedding": embedding})
        return turn_number

    def add_ai(self, text: str) -> None:
        """Append the assistant response to the conversation buffer."""
        self.buffer.append({"role": "AI", "text": text})

    def _extract_facts(self, text: str) -> None:
        """Recognize common name, city, and order-ID statements."""
        name_match = re.search(r"\bmy name is\s+([A-Za-z][A-Za-z'-]*)", text, flags=re.IGNORECASE)
        if not name_match:
            name_match = re.search(r"\bi am\s+([A-Za-z][A-Za-z'-]*)", text, flags=re.IGNORECASE)
            if name_match and name_match.group(1).lower() == "from":
                name_match = None
        if name_match:
            self.key_facts["customer_name"] = name_match.group(1).title()
        city_match = re.search(r"\b(?:i am from|i'm from)\s+([A-Za-z][A-Za-z .'-]*)", text,
                               flags=re.IGNORECASE)
        if city_match:
            self.key_facts["city"] = city_match.group(1).strip().rstrip(".,!? ").title()
        order_ids = re.findall(r"\bORD\d{6}\b", text, flags=re.IGNORECASE)
        if order_ids:
            self.key_facts["last_order_id"] = order_ids[-1].upper()

    def facts_view(self) -> dict[str, str]:
        """Return key facts using safe defaults for facts not provided yet."""
        return {
            "customer_name": self.key_facts.get("customer_name", "unknown") or "unknown",
            "city": self.key_facts.get("city", "unknown") or "unknown",
            "last_order_id": self.key_facts.get("last_order_id", "unknown") or "unknown",
        }

    def recall(self, query: str, k: int = 2) -> list[dict[str, Any]]:
        """Return the k most similar prior user turns by cosine similarity."""
        if k <= 0 or not self.vector_memory:
            return []
        query_vector = _load_embedder().encode([query or " "], convert_to_numpy=True,
                                               show_progress_bar=False)[0]
        matches = [{"turn_number": item["turn_number"], "text": item["text"],
                    "similarity": cosine_sim(query_vector, item["embedding"])}
                   for item in self.vector_memory]
        return sorted(matches, key=lambda item: item["similarity"], reverse=True)[:k]

    def history_for_prompt(self) -> str:
        """Return the most recent whole buffer messages that fit the 150-token budget."""
        selected: list[str] = []
        token_count = 0
        for turn in reversed(self.buffer):
            line = f"{turn['role']}: {turn['text']}"
            line_tokens = len(line.split())
            if token_count + line_tokens > MAX_CONTEXT_TOKENS:
                break
            selected.append(line)
            token_count += line_tokens
        return "\n".join(reversed(selected))

    def history_token_count(self) -> int:
        """Count whitespace-delimited tokens in the prompt-visible history."""
        return len(self.history_for_prompt().split())

    def buffer_token_count(self) -> int:
        """Count whitespace-delimited tokens across all retained buffer messages."""
        return sum(len(f"{turn['role']}: {turn['text']}".split()) for turn in self.buffer)

    def older_turns_dropped(self) -> bool:
        """Report whether the bounded history view omits any retained buffer messages."""
        return len(self.history_for_prompt().splitlines()) < len(self.buffer)
