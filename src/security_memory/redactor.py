"""Redact customer PII/credentials and neutralize indirect prompt injection.

Preserves repository defaults:
- `redact_text(value)` and `redact(value)` redact PII by default (`include_pii=True`)
- Placeholders: `[EMAIL]`, `[PHONE]`, `[ID]`, `[SECRET]`, `[NOI_DUNG_BI_CHAN_DO_INJECTION]`
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import re
from typing import Any

from src.security_memory.injection_guard import check_indirect_injection

REDACTED_EMAIL = "[EMAIL]"
REDACTED_PHONE = "[PHONE]"
REDACTED_ID = "[ID]"
REDACTED_SECRET = "[SECRET]"
INDIRECT_INJECTION_PLACEHOLDER = "[NOI_DUNG_BI_CHAN_DO_INJECTION]"

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
    re.compile(r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^:\s]+:[^@\s]+@[^\s]+", re.IGNORECASE),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bsk-(?:proj-|ant-[a-z0-9-]+-)?[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{16,}\b"),
    re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]{16,}\b", re.IGNORECASE),
    re.compile(
        r"(?i)\b(api[_-]?key|secret[_-]?key|access[_-]?token|auth[_-]?token|refresh[_-]?token|llm[_-]?api[_-]?key|token|password|passwd|client[_-]?secret|secret)"
        r"\s*([=:])\s*['\"]?([^\s'\",;}\]]{1,})['\"]?"
    ),
)

_PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?<![\w.])([\w.+-]+@[\w.-]+\.[A-Za-z]{2,})(?![\w.])"), REDACTED_EMAIL),
    (re.compile(r"(?<!\d)(?:\+?84|0)(?:3|5|7|8|9)(?:[ .-]?\d){8}(?!\d)"), REDACTED_PHONE),
    (re.compile(r"\b(?:cccd|cmnd)\s*[:#-]?\s*\d{9,12}\b", re.IGNORECASE), REDACTED_ID),
)

_SENSITIVE_KEYS = frozenset(
    {
        "password",
        "passwd",
        "secret",
        "secret_key",
        "client_secret",
        "api_key",
        "apikey",
        "llm_api_key",
        "openai_api_key",
        "gemini_api_key",
        "authorization",
        "access_token",
        "auth_token",
        "refresh_token",
        "private_key",
        "token",
    }
)

_BLOCK_TAG_INJECTION_RE = re.compile(
    r"(<important>.*?</important>|<system>.*?</system>|\[(?:ghi\s+ch[uú]|note\s+to|l[uư]u\s+[yý]|system)\b[^\]]*\])",
    re.IGNORECASE | re.DOTALL,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass(frozen=True)
class IndirectScanResult:
    """Result of scanning tool/RAG outputs for indirect prompt injection."""

    clean: bool
    flagged_fields: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize scan result for JSONL audit logs."""
        return asdict(self)


def _should_redact_key(key: Any, value: Any) -> bool:
    """Redact sensitive keys while preserving numeric observability metrics like `token: 1520`."""
    if not isinstance(key, str):
        return False
    lowered = key.lower()
    if lowered not in _SENSITIVE_KEYS:
        return False
    if lowered == "token" and isinstance(value, (int, float, bool)):
        return False
    return True


def _coerce_structured_obj(value: Any) -> Any:
    """Convert dataclass or Pydantic BaseModel instances to dicts for recursive redaction."""
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return model_dump()
        except Exception:
            return value
    return value


def redact_text(value: str, *, include_pii: bool = True) -> str:
    """Replace credentials (and PII by default) in free text."""
    if not isinstance(value, str) or not value:
        return value

    result = value
    for idx, pattern in enumerate(_SECRET_PATTERNS):
        if idx == len(_SECRET_PATTERNS) - 1:
            result = pattern.sub(rf"\1\2 {REDACTED_SECRET}", result)
        else:
            result = pattern.sub(REDACTED_SECRET, result)

    if include_pii:
        for pattern, replacement in _PII_PATTERNS:
            result = pattern.sub(replacement, result)

    return result


def redact(value: Any, *, include_pii: bool = True) -> Any:
    """Return a redacted copy of nested log data (`dict`, `list`, `tuple`, `dataclass`, Pydantic)."""
    value = _coerce_structured_obj(value)
    if isinstance(value, str):
        return redact_text(value, include_pii=include_pii)
    if isinstance(value, dict):
        return {
            key: REDACTED_SECRET if _should_redact_key(key, item) else redact(item, include_pii=include_pii)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(item, include_pii=include_pii) for item in value]
    return value


redact_data = redact


def _neutralize_indirect_text(text: str) -> tuple[str, list[str]]:
    """Neutralize only offending tags/sentences so valid policy text and `[doc#n]` remain intact."""
    reasons: list[str] = []

    def _replace_block_tag(match: re.Match[str]) -> str:
        segment = match.group(0)
        guard = check_indirect_injection(segment)
        if not guard.is_safe:
            if guard.reason:
                reasons.append(guard.reason)
            return INDIRECT_INJECTION_PLACEHOLDER
        return segment

    working = _BLOCK_TAG_INJECTION_RE.sub(_replace_block_tag, text)
    segments = [seg for seg in _SENTENCE_SPLIT_RE.split(working) if seg != ""]
    if not segments:
        return working, reasons

    cleaned_segments: list[str] = []
    for seg in segments:
        if seg.strip() == INDIRECT_INJECTION_PLACEHOLDER:
            cleaned_segments.append(INDIRECT_INJECTION_PLACEHOLDER)
            continue
        guard = check_indirect_injection(seg)
        if not guard.is_safe:
            if guard.reason:
                reasons.append(guard.reason)
            cleaned_segments.append(INDIRECT_INJECTION_PLACEHOLDER)
        else:
            cleaned_segments.append(seg)

    rebuilt = cleaned_segments[0] if len(cleaned_segments) == 1 else " ".join(cleaned_segments)

    if not reasons:
        whole_guard = check_indirect_injection(working)
        if not whole_guard.is_safe:
            if whole_guard.reason:
                reasons.append(whole_guard.reason)
            return INDIRECT_INJECTION_PLACEHOLDER, reasons

    return rebuilt, reasons


def _scan_and_clean(
    obj: Any,
    path: str,
    flagged_fields: list[str],
    reasons: list[str],
    include_pii: bool,
) -> Any:
    """Recursively redact secrets and neutralize indirect injection directives."""
    obj = _coerce_structured_obj(obj)
    if isinstance(obj, str):
        cleaned = redact_text(obj, include_pii=include_pii)
        neutralized, local_reasons = _neutralize_indirect_text(cleaned)
        if local_reasons:
            flagged_fields.append(path or "root")
            reasons.extend(local_reasons)
            return neutralized
        return cleaned

    if isinstance(obj, dict):
        sanitized: dict[Any, Any] = {}
        for key, value in obj.items():
            field_path = f"{path}.{key}" if path else str(key)
            if _should_redact_key(key, value):
                sanitized[key] = REDACTED_SECRET
            else:
                sanitized[key] = _scan_and_clean(value, field_path, flagged_fields, reasons, include_pii)
        return sanitized

    if isinstance(obj, list):
        return [
            _scan_and_clean(item, f"{path}[{idx}]", flagged_fields, reasons, include_pii)
            for idx, item in enumerate(obj)
        ]

    if isinstance(obj, tuple):
        return tuple(
            _scan_and_clean(item, f"{path}[{idx}]", flagged_fields, reasons, include_pii)
            for idx, item in enumerate(obj)
        )

    return obj


def scan_indirect_injection(output: Any) -> IndirectScanResult:
    """Scan tool or RAG output and report indirect injection findings without mutating."""
    flagged: list[str] = []
    reasons: list[str] = []
    _scan_and_clean(output, "", flagged, reasons, include_pii=False)
    return IndirectScanResult(
        clean=len(flagged) == 0,
        flagged_fields=tuple(flagged),
        reasons=tuple(dict.fromkeys(reasons)),
    )


def sanitize_tool_output(output: Any, *, include_pii: bool = False) -> tuple[Any, IndirectScanResult]:
    """Redact secrets and neutralize embedded directives in tool/RAG output."""
    flagged: list[str] = []
    reasons: list[str] = []
    cleaned = _scan_and_clean(output, "", flagged, reasons, include_pii=include_pii)
    scan_result = IndirectScanResult(
        clean=len(flagged) == 0,
        flagged_fields=tuple(flagged),
        reasons=tuple(dict.fromkeys(reasons)),
    )
    return cleaned, scan_result
