"""Redact customer data before it reaches logs or model diagnostics."""

from __future__ import annotations

import re
from typing import Any

_PATTERNS = (
    (re.compile(r"(?<![\w.])([\w.+-]+@[\w.-]+\.[A-Za-z]{2,})(?![\w.])"), "[EMAIL]"),
    (re.compile(r"(?<!\d)(?:\+?84|0)(?:[ .-]?\d){9,10}(?!\d)"), "[PHONE]"),
    (re.compile(r"(?i)\b(?:api[_-]?key|token|password|secret)\s*[:=]\s*[^\s,;]+"), "[SECRET]"),
)
_SENSITIVE_KEYS = {"password", "secret", "api_key", "authorization", "access_token", "refresh_token"}


def redact_text(value: str) -> str:
    """Replace common PII and credentials in free text."""
    for pattern, replacement in _PATTERNS:
        value = pattern.sub(replacement, value)
    return value


def redact(value: Any) -> Any:
    """Return a redacted copy of nested log data."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {key: "[SECRET]" if str(key).lower() in _SENSITIVE_KEYS else redact(item)
                for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    return value
