"""Append-only JSONL audit trail with automatic redaction.

Preserves `log_event(event, details=None, *, path=AUDIT_LOG_FILE)` and adds
`log_tool_call`, `log_guard_event`, and `AuditLogger` for tool-guard integration.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from src.core.config import AUDIT_LOG_FILE
from src.security_memory.redactor import redact

_AUDIT_LOCK = Lock()


def log_event(event: str, details: dict[str, Any] | None = None, *, path: Path = AUDIT_LOG_FILE) -> dict[str, Any]:
    if not event or not event.strip():
        raise ValueError("event must be nonempty")
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), "event": event, "details": redact(details or {})}
    path = Path(path)
    with _AUDIT_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    return record

def log_tool_call(
    *,
    session_id: str,
    tool_name: str,
    args: dict[str, Any],
    result: Any,
    tainted: bool,
    blocked: bool,
    decision: dict[str, Any] | None = None,
    indirect_scan: dict[str, Any] | None = None,
    hitl_decision: str | None = None,
    path: Path = AUDIT_LOG_FILE,
) -> dict[str, Any]:
    """Append a redacted tool execution/block record to the JSONL audit log."""
    return log_event(
        "tool_call",
        {
            "session_id": session_id,
            "tool_name": tool_name,
            "args": args,
            "result": result,
            "tainted": tainted,
            "blocked": blocked,
            "decision": decision,
            "indirect_scan": indirect_scan,
            "hitl_decision": hitl_decision,
        },
        path=path,
    )


def log_guard_event(
    *,
    session_id: str,
    stage: str,
    guard_result: Any,
    sample_preview: str | None = None,
    path: Path = AUDIT_LOG_FILE,
) -> dict[str, Any]:
    """Append a redacted input/output security guard decision to the JSONL audit log."""
    if hasattr(guard_result, "model_dump"):
        guard_dict = guard_result.model_dump()
    elif hasattr(guard_result, "to_dict"):
        guard_dict = guard_result.to_dict()
    else:
        guard_dict = guard_result
    return log_event(
        "security_guard",
        {
            "session_id": session_id,
            "stage": stage,
            "guard": guard_dict,
            "sample_preview": sample_preview,
        },
        path=path,
    )


class AuditLogger:
    """Convenience wrapper binding a target JSONL log path for `GuardedToolExecutor`."""

    def __init__(self, log_path: str | Path = AUDIT_LOG_FILE, *, include_pii_redaction: bool = True) -> None:
        self.log_path = Path(log_path)
        self.include_pii_redaction = include_pii_redaction

    def log_event(self, event: str, details: dict[str, Any] | None = None) -> dict[str, Any]:
        if not event or not event.strip():
            raise ValueError("event must be nonempty")
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "details": redact(details or {}, include_pii=self.include_pii_redaction),
        }
        with _AUDIT_LOCK:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        return record

    def log_tool_call(
        self,
        *,
        session_id: str,
        tool_name: str,
        args: dict[str, Any],
        result: Any,
        tainted: bool,
        blocked: bool,
        decision: dict[str, Any] | None = None,
        indirect_scan: dict[str, Any] | None = None,
        hitl_decision: str | None = None,
    ) -> dict[str, Any]:
        return self.log_event(
            "tool_call",
            {
                "session_id": session_id,
                "tool_name": tool_name,
                "args": args,
                "result": result,
                "tainted": tainted,
                "blocked": blocked,
                "decision": decision,
                "indirect_scan": indirect_scan,
                "hitl_decision": hitl_decision,
            },
        )

    def log_guard_event(
        self,
        *,
        session_id: str,
        stage: str,
        guard_result: Any,
        sample_preview: str | None = None,
    ) -> dict[str, Any]:
        if hasattr(guard_result, "model_dump"):
            guard_dict = guard_result.model_dump()
        elif hasattr(guard_result, "to_dict"):
            guard_dict = guard_result.to_dict()
        else:
            guard_dict = guard_result
        return self.log_event(
            "security_guard",
            {
                "session_id": session_id,
                "stage": stage,
                "guard": guard_dict,
                "sample_preview": sample_preview,
            },
        )
