from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any, Literal

from src.core.config import AUDIT_LOG_FILE, LEDGER_FILE, MEMORY_DIR
from src.core.contracts import HITLRequest, ToolResult
from src.agent_tools.local_tools import create_return, process_refund
from src.security_memory.audit_logger import log_tool_call

DEFAULT_CHECKPOINT_FILE = MEMORY_DIR / "hitl_checkpoints.json"


def _load_checkpoints(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8").strip()
    return json.loads(text) if text else {}


def _save_checkpoints(path: Path, data: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def interrupt(
    session_id: str,
    tool_name: str,
    tool_args: dict[str, Any],
    reason: str,
    checkpoint_file: Path = DEFAULT_CHECKPOINT_FILE,
) -> HITLRequest:
    """Dừng luồng trước khi chạy tool Lv 3 và lưu trạng thái chờ duyệt."""
    checkpoint_id = f"HITL-{uuid.uuid4().hex[:8].upper()}"
    req = HITLRequest(
        checkpoint_id=checkpoint_id,
        session_id=session_id,
        tool_name=tool_name,
        tool_args=tool_args,
        reason=reason,
        status="pending",
    )
    store = _load_checkpoints(checkpoint_file)
    store[checkpoint_id] = req.model_dump()
    _save_checkpoints(checkpoint_file, store)
    return req


def resolve_checkpoint(
    checkpoint_id: str,
    decision: Literal["approved", "rejected"],
    checkpoint_file: Path = DEFAULT_CHECKPOINT_FILE,
    ledger_file: Path = LEDGER_FILE,
    audit_log_path: Path | None = AUDIT_LOG_FILE,
) -> dict[str, Any]:
    """Xử lý quyết định Approve/Reject của nhân viên cho checkpoint Lv 3."""
    store = _load_checkpoints(checkpoint_file)
    if checkpoint_id not in store:
        return {"ok": False, "error": f"Không tìm thấy checkpoint '{checkpoint_id}'."}

    record = store[checkpoint_id]
    if record["status"] != "pending":
        return {"ok": False, "error": f"Checkpoint '{checkpoint_id}' đã được xử lý ({record['status']})."}

    record["status"] = decision
    tool_result: ToolResult | None = None

    if decision == "approved":
        tool_name = record["tool_name"]
        args = dict(record["tool_args"])
        args["session_id"] = record["session_id"]
        args["ledger_file"] = ledger_file

        if tool_name == "process_refund":
            tool_result = process_refund(**args)
        elif tool_name == "create_return":
            tool_result = create_return(**args)
        else:
            return {"ok": False, "error": f"Tool '{tool_name}' không hỗ trợ HITL."}

    store[checkpoint_id] = record
    _save_checkpoints(checkpoint_file, store)

    if audit_log_path is not None:
        log_tool_call(
            session_id=record["session_id"],
            tool_name=record["tool_name"],
            args=dict(record["tool_args"]),
            result=tool_result.model_dump() if tool_result else {"status": "rejected_no_write"},
            tainted=False,
            blocked=(decision == "rejected"),
            hitl_decision=decision,
            path=audit_log_path,
        )

    return {
        "ok": True,
        "checkpoint_id": checkpoint_id,
        "status": decision,
        "tool_result": tool_result.model_dump() if tool_result else None,
    }
