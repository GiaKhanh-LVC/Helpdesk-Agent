"""Append-only JSONL audit trail with automatic redaction."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core.config import AUDIT_LOG_FILE
from src.security_memory.redactor import redact


def log_event(event: str, details: dict[str, Any] | None = None, *, path: Path = AUDIT_LOG_FILE) -> dict[str, Any]:
    if not event or not event.strip():
        raise ValueError("event must be nonempty")
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event, "details": redact(details or {})}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return record
