from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from src.core.config import AUDIT_LOG_FILE, MAX_AGENT_STEPS, TICKETS_FILE
from src.core.contracts import IntentSchema, ToolResult
from src.agent_tools.handoff import create_handoff_packet
from src.agent_tools.hitl_checkpoint import DEFAULT_CHECKPOINT_FILE, interrupt
from src.agent_tools.local_tools import HIGH_IMPACT_TOOLS, TOOL_REGISTRY
from src.security_memory.audit_logger import log_tool_call
from src.security_memory.redactor import sanitize_tool_output
from src.security_memory.tool_guard import (
    DEFAULT_TOOL_POLICIES,
    SecurityContext,
    authorize_tool_call,
)

# Type cho hàm LLM được inject từ ngoài (hoặc mock khi test)
# call_llm(messages: list[dict]) -> dict:
#   {"type": "tool_call", "tool_name": "...", "args": {...}}
#   hoặc {"type": "final", "reply": "..."}
LLMCallable = Callable[[list[dict[str, Any]]], dict[str, Any]]


def run_agent_loop(
    intent: IntentSchema,
    user_message: str,
    session_id: str,
    user_id: str,
    call_llm: LLMCallable,
    max_steps: int = MAX_AGENT_STEPS,
    checkpoint_file: Path = DEFAULT_CHECKPOINT_FILE,
    tickets_file: Path = TICKETS_FILE,
    tool_registry: dict[str, Callable] | None = None,
    security_ctx: SecurityContext | None = None,
    audit_log_path: Path | None = AUDIT_LOG_FILE,
) -> dict[str, Any]:
    """Chạy vòng lặp Agent với Step Budget, Loop Detector, Tool Guard, HITL Gate và Audit Log JSONL."""
    ctx = security_ctx or SecurityContext(session_id=session_id, customer_id=user_id)
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": user_message, "intent": intent.model_dump()}
    ]
    seen_calls: set[str] = set()
    tool_history: list[dict[str, Any]] = []

    def _audit(
        tool_name: str,
        args: dict[str, Any],
        result: dict[str, Any],
        *,
        blocked: bool,
        decision: dict[str, Any] | None = None,
        indirect_scan: dict[str, Any] | None = None,
        hitl_decision: str | None = None,
    ) -> None:
        if audit_log_path is None:
            return
        log_tool_call(
            session_id=session_id,
            tool_name=tool_name,
            args=args,
            result=result,
            tainted=ctx.tainted,
            blocked=blocked,
            decision=decision,
            indirect_scan=indirect_scan,
            hitl_decision=hitl_decision,
            path=audit_log_path,
        )

    for step in range(1, max_steps + 1):
        decision = call_llm(messages)
        if decision.get("type") == "final":
            return {
                "status": "completed",
                "reply": decision.get("reply", ""),
                "steps_used": step,
                "tool_history": tool_history,
                "tainted": ctx.tainted,
            }

        tool_name = decision.get("tool_name", "")
        tool_args = decision.get("args", {})

        # Loop Detector: chặn gọi lặp lại y hệt cùng 1 tool + args
        call_sig = f"{tool_name}:{json.dumps(tool_args, sort_keys=True, ensure_ascii=False)}"
        if call_sig in seen_calls:
            handoff = create_handoff_packet(
                session_id=session_id,
                user_id=user_id,
                reason="Phát hiện Agent lặp vô hạn (Loop Detector)",
                summary=f"Lặp lại lệnh {tool_name} với args {tool_args} tại bước {step}.",
                order_id=intent.order_id,
                phone=intent.phone,
                tickets_file=tickets_file,
            )
            return {
                "status": "handoff",
                "reply": "Hệ thống đang chuyển yêu cầu của bạn đến nhân viên hỗ trợ trực tiếp.",
                "handoff": handoff,
                "steps_used": step,
            }
        seen_calls.add(call_sig)

        # Tool Guard: kiểm tra allowlist, scope order_id, email ngoài & cờ tainted
        auth = authorize_tool_call(tool_name, tool_args, ctx, human_approved=False)
        if auth.action == "block":
            blocked_res = ToolResult(
                ok=False,
                data={"decision": auth.to_dict()},
                error=auth.reason,
                hint="Từ chối thực thi và kiểm tra lại phạm vi dữ liệu.",
            )
            _audit(
                tool_name,
                tool_args,
                blocked_res.model_dump(),
                blocked=True,
                decision=auth.to_dict(),
            )
            tool_history.append({"tool": tool_name, "args": tool_args, "result": blocked_res.model_dump()})
            return {
                "status": "blocked",
                "reply": "Yêu cầu bị chặn do vi phạm quy tắc phân quyền dữ liệu.",
                "decision": auth.to_dict(),
                "steps_used": step,
                "tool_history": tool_history,
                "tainted": ctx.tainted,
            }

        # HITL Gate: Dừng trước khi chạy tool Lv 3 hoặc tool ghi (Lv >= 2) khi phiên đang tainted
        if auth.action == "require_approval" or tool_name in HIGH_IMPACT_TOOLS:
            hitl_req = interrupt(
                session_id=session_id,
                tool_name=tool_name,
                tool_args=tool_args,
                reason=auth.reason if auth.action == "require_approval" else f"Yêu cầu duyệt tác vụ Lv 3: {tool_name}",
                checkpoint_file=checkpoint_file,
            )
            _audit(
                tool_name,
                tool_args,
                {"status": "waiting_hitl", "hitl_checkpoint_id": hitl_req.checkpoint_id},
                blocked=True,
                decision=auth.to_dict(),
                hitl_decision="pending",
            )
            return {
                "status": "waiting_hitl",
                "reply": (
                    f"Yêu cầu {tool_name} đã được ghi nhận (Mã duyệt: {hitl_req.checkpoint_id}) "
                    "và đang chờ nhân viên xác nhận."
                ),
                "hitl_checkpoint_id": hitl_req.checkpoint_id,
                "steps_used": step,
                "tool_history": tool_history,
                "tainted": ctx.tainted,
            }

        # Thực thi tool Lv 0-2 (giữ try/except TypeError từ origin/main)
        registry = TOOL_REGISTRY if tool_registry is None else tool_registry
        tool_fn = registry.get(tool_name)
        scan_dict: dict[str, Any] | None = None
        if not tool_fn:
            result = ToolResult(
                ok=False,
                error=f"Tool '{tool_name}' không tồn tại.",
                hint=f"Chỉ dùng các tool: {list(TOOL_REGISTRY.keys())}",
            )
        else:
            try:
                result = tool_fn(**tool_args)
            except TypeError as exc:
                result = ToolResult(
                    ok=False,
                    error=f"Sai tham số khi gọi '{tool_name}': {exc}",
                    hint="Kiểm tra lại tên và kiểu tham số truyền vào tool.",
                )
            else:
                cleaned_data, scan = sanitize_tool_output(result.data)
                scan_dict = scan.to_dict()
                policy = DEFAULT_TOOL_POLICIES.get(tool_name)
                if not scan.clean or (policy and policy.untrusted_output):
                    ctx.mark_tainted(f"tool:{tool_name}")
                if not scan.clean:
                    result = result.model_copy(update={"data": cleaned_data})

        _audit(
            tool_name,
            tool_args,
            result.model_dump(),
            blocked=False,
            decision=auth.to_dict(),
            indirect_scan=scan_dict,
        )
        tool_history.append({"tool": tool_name, "args": tool_args, "result": result.model_dump()})
        messages.append({"role": "tool", "name": tool_name, "content": result.model_dump()})

    # Hết Step Budget -> chuyển Handoff
    handoff = create_handoff_packet(
        session_id=session_id,
        user_id=user_id,
        reason="Vượt quá giới hạn bước xử lý (Step Budget)",
        summary=f"Đã chạy {max_steps} bước cho câu hỏi: {user_message}",
        order_id=intent.order_id,
        phone=intent.phone,
        tickets_file=tickets_file,
    )
    return {
        "status": "handoff",
        "reply": "Yêu cầu phức tạp, hệ thống đã chuyển cho nhân viên hỗ trợ.",
        "handoff": handoff,
        "steps_used": max_steps,
    }
