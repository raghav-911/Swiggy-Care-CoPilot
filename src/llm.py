"""Deterministic local answer function used instead of an external LLM."""

from __future__ import annotations

import re


def mock_llm(prompt: str) -> str:
    """Answer from the first retrieved policy chunk, optionally acknowledging tagged memory."""
    runtime_start = prompt.rfind("Retrieved context:")
    if runtime_start < 0:
        return "No policy found for this question."
    runtime_prompt = prompt[runtime_start:]
    memory_match = re.search(r"\[MEMORY\](.*?)\[/MEMORY\]", runtime_prompt,
                             flags=re.DOTALL | re.IGNORECASE)
    memory_text = memory_match.group(1).strip() if memory_match else ""
    runtime_context = re.search(r"Retrieved context:\s*(.*?)\n\s*\[MEMORY\]", runtime_prompt,
                                flags=re.DOTALL | re.IGNORECASE)
    if not runtime_context:
        return "No policy found for this question."
    policy_match = re.search(
        r"\[POLICY\s+id=(P\d+)\](.*?)\[/POLICY\]", runtime_context.group(1),
        flags=re.DOTALL | re.IGNORECASE,
    )
    if not policy_match:
        return "No policy found for this question."
    policy_id = policy_match.group(1).upper()
    policy_text = re.sub(r"^\s*###\s+P\d+\s+—\s+[^\r\n]+\s*", "", policy_match.group(2), count=1)
    policy_text = re.sub(r"\s+", " ", policy_text).strip()
    if not policy_text:
        return "No policy found for this question."
    prefix = f"I remember: {memory_text} " if memory_text else ""
    return f"{prefix}According to policy {policy_id}, {policy_text} [{policy_id}]."
