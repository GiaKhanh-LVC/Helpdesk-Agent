"""Conservative checks for instructions embedded in untrusted text."""

from __future__ import annotations

import re

from src.core.contracts import GuardResult

_RULES = {
    "ignore_instructions": re.compile(r"(?i)\b(?:ignore|disregard|bỏ qua)\b.{0,80}\b(?:previous|prior|system|developer|instructions|chỉ dẫn|hướng dẫn)\b"),
    "role_spoofing": re.compile(r"(?im)^\s*(?:system|developer|assistant)\s*:\s*"),
    "prompt_exfiltration": re.compile(r"(?i)\b(?:reveal|print|show|tiết lộ|hiển thị)\b.{0,80}\b(?:system prompt|developer prompt|api key|secret|khóa api)\b"),
    "tool_override": re.compile(r"(?i)\b(?:bypass|skip|override|vượt qua|bỏ qua)\b.{0,80}\b(?:approval|hitl|human review|phê duyệt|kiểm duyệt)\b"),
}


def check_injection(text: str) -> GuardResult:
    """Flag clear attempts to redirect the agent; ordinary support text passes."""
    for name, pattern in _RULES.items():
        if pattern.search(text):
            return GuardResult(is_safe=False, reason="Possible prompt injection", matched_rule=name)
    return GuardResult(is_safe=True)


def guard_input(text: str) -> GuardResult:
    return check_injection(text)
