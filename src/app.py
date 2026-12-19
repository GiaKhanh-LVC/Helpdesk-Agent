from __future__ import annotations

import sys
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

_ROOT_DIR = str(Path(__file__).resolve().parents[1])
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.agent_tools.agent_loop import run_agent_loop
from src.agent_tools.handoff import create_handoff_packet
from src.agent_tools.hitl_checkpoint import resolve_checkpoint
from src.agent_tools.local_tools import get_order_status
from src.core.contracts import ChatRequest, ChatResponse, IntentSchema, RouteType
from src.security_memory.audit_logger import log_event, log_guard_event
from src.security_memory.injection_guard import check_injection, check_output_leak
from src.security_memory.redactor import sanitize_tool_output
from src.security_memory.router_schema import route_message

_CACHE: Any = None


def _get_cache():
    global _CACHE
    if _CACHE is None:
        from src.rag_cache.output_cache import PolicyOutputCache

        _CACHE = PolicyOutputCache()
    return _CACHE


def _classify_intent(message: str) -> IntentSchema:
    """Delegate routing and injection blocking to `src.security_memory`."""
    guard = check_injection(message)
    if not guard.is_safe:
        return IntentSchema(
            route=RouteType.BLOCKED,
            intent=guard.matched_rule or "prompt_injection",
            confidence=1.0,
        )
    return route_message(message)


def _make_local_agent_llm(intent: IntentSchema, session_id: str, user_id: str):
    """Local deterministic LLM adapter for agent_loop (replaceable with real LLM)."""

    def _call_llm(messages: list[dict[str, Any]]) -> dict[str, Any]:
        last = messages[-1]
        if last.get("role") == "tool":
            tool_name = last.get("name")
            res = last.get("content", {})
            if not res.get("ok"):
                err = res.get("error", "Không thể thực hiện thao tác.")
                hint = res.get("hint", "")
                return {"type": "final", "reply": f"{err} {hint}".strip()}
            data = res.get("data", {})
            if tool_name == "check_inventory":
                return {
                    "type": "final",
                    "reply": (
                        f"Sản phẩm {data.get('name')} ({data.get('product_id')}): "
                        f"tồn kho {data.get('stock')} tại {data.get('warehouse')}, "
                        f"giá {data.get('price'):,}đ ({data.get('status')})."
                    ),
                }
            if tool_name == "list_inventory":
                items = data if isinstance(data, list) else []
                if not items:
                    return {"type": "final", "reply": "Hiện chưa có sản phẩm nào trong kho."}
                lines = [
                    f"• {item.get('product_id')} — {item.get('name')}: "
                    f"{item.get('price'):,}đ (còn {item.get('stock')})"
                    for item in items
                ]
                return {
                    "type": "final",
                    "reply": "Danh sách sản phẩm hiện có:\n" + "\n".join(lines),
                }
            if tool_name == "get_order_status":
                return {
                    "type": "final",
                    "reply": f"Đơn hàng {data.get('order_id')}: trạng thái {data.get('status')}.",
                }
            if tool_name == "create_ticket":
                return {
                    "type": "final",
                    "reply": f"Đã tạo ticket hỗ trợ {data.get('ticket_id')} (trạng thái: {data.get('status')}).",
                }
            return {"type": "final", "reply": f"Kết quả {tool_name}: {data}"}

        user_text = str(messages[0].get("content", ""))
        lower = user_text.casefold()
        if "hoàn tiền" in lower or "refund" in lower:
            amount = 100000
            if intent.order_id:
                row = get_order_status(intent.order_id)
                if row.ok and isinstance(row.data, dict) and isinstance(row.data.get("total"), (int, float)):
                    amount = row.data["total"]
            return {
                "type": "tool_call",
                "tool_name": "process_refund",
                "args": {
                    "order_id": intent.order_id or "ORD-UNKNOWN",
                    "amount": amount,
                    "reason": user_text or "Yêu cầu hoàn tiền",
                },
            }
        if "trả hàng" in lower or "return" in lower:
            return {
                "type": "tool_call",
                "tool_name": "create_return",
                "args": {
                    "order_id": intent.order_id or "ORD-UNKNOWN",
                    "reason": user_text or "Yêu cầu trả hàng",
                },
            }
        if "ticket" in lower:
            return {
                "type": "tool_call",
                "tool_name": "create_ticket",
                "args": {
                    "session_id": session_id,
                    "user_id": user_id,
                    "subject": "Yêu cầu hỗ trợ từ khách hàng",
                    "description": user_text,
                    "order_id": intent.order_id,
                    "phone": intent.phone,
                },
            }
        if not intent.product_id and any(
            k in lower for k in ("sản phẩm nào", "sản phẩm gì", "danh sách sản phẩm", "bán những gì", "san pham nao")
        ):
            return {
                "type": "tool_call",
                "tool_name": "list_inventory",
                "args": {},
            }
        if intent.product_id or "tồn kho" in lower or "còn hàng" in lower or "hết hàng" in lower:
            return {
                "type": "tool_call",
                "tool_name": "check_inventory",
                "args": {"product_id": intent.product_id or ""},
            }
        if intent.order_id:
            return {
                "type": "tool_call",
                "tool_name": "get_order_status",
                "args": {"order_id": intent.order_id},
            }
        return {
            "type": "final",
            "reply": "Vui lòng cung cấp mã đơn hàng (vd: ORD-1001) hoặc mã sản phẩm (vd: SP001) để mình kiểm tra giúp bạn.",
        }

    return _call_llm


def _synthesize_policy_reply(chunks: list[Any], verify_citations_fn) -> tuple[str, list[str], bool]:
    """Build a clean, readable policy answer with [doc#n] citations and indirect injection scan."""
    if not chunks:
        return "Xin lỗi, mình chưa tìm thấy thông tin chính sách phù hợp.", [], False

    top = chunks[0]
    cleaned_content, scan = sanitize_tool_output(top.content)
    lines = [
        ln.strip()
        for ln in str(cleaned_content).splitlines()
        if ln.strip()
        and not ln.strip().startswith("#")
        and not ln.strip().startswith(f"[{top.doc_id}]")
    ]
    formatted: list[str] = []
    for ln in lines[:4]:
        clean = ln.replace("**", "").strip()
        if clean.startswith("- "):
            clean = "• " + clean[2:].strip()
        formatted.append(clean)

    body = "\n".join(formatted) if formatted else str(cleaned_content).replace("**", "").strip()
    reply = f"Theo chính sách của cửa hàng:\n{body} [{top.doc_id}]"
    check = verify_citations_fn(reply, chunks)
    return reply, check.citations, (not scan.clean)


def handle_chat(req: ChatRequest) -> ChatResponse:
    """Unified pipeline coordinating security_memory Guard/Router -> RAG+Cache -> AgentLoop+HITL."""
    guard = check_injection(req.message)
    if not guard.is_safe:
        log_guard_event(
            session_id=req.session_id,
            stage="input",
            guard_result=guard,
            sample_preview=req.message,
        )
        log_event(
            "chat_turn",
            {
                "session_id": req.session_id,
                "user_id": req.user_id,
                "route": RouteType.BLOCKED.value,
                "tainted": False,
                "blocked": True,
            },
        )
        return ChatResponse(
            reply="Yêu cầu bị từ chối vì chứa nội dung không hợp lệ về bảo mật.",
            route=RouteType.BLOCKED,
        )

    intent = route_message(req.message)

    # 1. Handoff (unknown/ambiguous or explicit human request)
    if intent.route == RouteType.HANDOFF:
        packet = create_handoff_packet(
            session_id=req.session_id,
            user_id=req.user_id,
            reason="Khách hàng cần hỗ trợ trực tiếp từ nhân viên",
            summary=req.message,
            order_id=intent.order_id,
            phone=intent.phone,
        )
        log_event(
            "chat_turn",
            {
                "session_id": req.session_id,
                "user_id": req.user_id,
                "route": RouteType.HANDOFF.value,
                "intent": intent.intent,
                "tainted": False,
                "blocked": False,
            },
        )
        ticket_id = (packet.get("ticket") or {}).get("ticket_id") or packet.get("handoff_id")
        return ChatResponse(
            reply=f"Mình đã chuyển yêu cầu sang nhân viên hỗ trợ (Ticket: {ticket_id}).",
            route=RouteType.HANDOFF,
            tool_status="handoff",
        )

    # 2. Policy RAG + Output Cache + Citation Checker
    if intent.route == RouteType.POLICY:
        try:
            from src.rag_cache.citation_checker import verify_citations
            from src.rag_cache.retriever import get_current_policy_version, retrieve

            policy_version = get_current_policy_version()
            cache = _get_cache()
            hit = cache.get(req.message, policy_version, RouteType.POLICY)
            if hit is not None:
                resp = ChatResponse(
                    reply=hit.reply,
                    route=RouteType.POLICY,
                    citations=hit.citations,
                    cache_hit=True,
                    tool_status=f"cache_{hit.hit_type}",
                )
            else:
                chunks = retrieve(req.message)
                reply, citations, tainted = _synthesize_policy_reply(chunks, verify_citations)
                if not tainted:
                    cache.set(
                        query=req.message,
                        policy_version=policy_version,
                        route=RouteType.POLICY,
                        reply=reply,
                        citations=citations,
                        retrieved_chunks=chunks,
                    )
                resp = ChatResponse(
                    reply=reply,
                    route=RouteType.POLICY,
                    citations=citations,
                    cache_hit=False,
                    tool_status="rag_retrieved",
                )
        except (ImportError, OSError) as exc:
            resp = ChatResponse(
                reply=f"Kho chính sách RAG chưa sẵn sàng ({exc}). Vui lòng cài `pip install -r requirements.txt`.",
                route=RouteType.HANDOFF,
                tool_status="rag_unavailable",
            )
    else:
        # 3. Order / Inventory / Return -> Agent Loop + Tools + HITL
        loop_res = run_agent_loop(
            intent=intent,
            user_message=req.message,
            session_id=req.session_id,
            user_id=req.user_id,
            call_llm=_make_local_agent_llm(intent, req.session_id, req.user_id),
        )
        resp = ChatResponse(
            reply=loop_res["reply"],
            route=RouteType.ORDER_RETURN,
            tool_status=loop_res["status"],
            hitl_checkpoint_id=loop_res.get("hitl_checkpoint_id"),
        )

    out_guard = check_output_leak(resp.reply)
    if not out_guard.is_safe:
        log_guard_event(
            session_id=req.session_id,
            stage="output",
            guard_result=out_guard,
            sample_preview=resp.reply,
        )
        resp = ChatResponse(
            reply="Cần nhân viên hỗ trợ xác minh thêm.",
            route=RouteType.HANDOFF,
            tool_status="output_leak_blocked",
        )

    log_event(
        "chat_turn",
        {
            "session_id": req.session_id,
            "user_id": req.user_id,
            "route": resp.route.value,
            "intent": intent.intent,
            "tool_status": resp.tool_status,
            "hitl_checkpoint_id": resp.hitl_checkpoint_id,
            "cache_hit": resp.cache_hit,
        },
    )
    return resp


def create_app(service=None, keep_warm=None, interval_seconds=300):
    """Create FastAPI app wrapping `src.llm_eval.service.Service`."""
    from fastapi import FastAPI
    from src.llm_eval.keep_warm import scheduler
    from src.llm_eval.service import Service

    service = service or Service()
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be positive")

    @asynccontextmanager
    async def lifespan(_app):
        try:
            with scheduler(keep_warm, interval_seconds):
                yield
        finally:
            service.backend.close()

    fastapi_app = FastAPI(lifespan=lifespan)

    @fastapi_app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest):
        result = service.chat(request)
        if keep_warm and result.route != "blocked":
            keep_warm.last_activity = datetime.now().astimezone()
        return result

    return fastapi_app


def _build_default_app():
    try:
        return create_app()
    except ModuleNotFoundError:
        return None


app = _build_default_app()


def run_cli() -> None:
    """Interactive terminal loop for unified testing."""
    session_id = f"sess-{uuid.uuid4().hex[:6]}"
    user_id = "user-demo"
    print("=== Helpdesk Agent Unified CLI (RAG + Cache + Agent Loop + HITL) ===")
    print("Gõ câu hỏi để test. Lệnh đặc biệt: /approve <ID>, /reject <ID>, exit")

    while True:
        try:
            msg = input("\nBạn: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nTạm biệt!")
            break

        if not msg:
            continue
        if msg.lower() in {"exit", "quit"}:
            break

        if msg.startswith("/approve ") or msg.startswith("/reject "):
            action, cp_id = msg.split(maxsplit=1)
            decision = "approved" if action == "/approve" else "rejected"
            res = resolve_checkpoint(cp_id.strip(), decision)  # type: ignore[arg-type]
            print("HITL:", res)
            continue

        resp = handle_chat(ChatRequest(session_id=session_id, user_id=user_id, message=msg))
        print(
            f"Bot [{resp.route.value} | status={resp.tool_status} | "
            f"cache_hit={resp.cache_hit} | citations={resp.citations}]:\n{resp.reply}"
        )
        if resp.hitl_checkpoint_id:
            print(f"-> Gõ `/approve {resp.hitl_checkpoint_id}` hoặc `/reject {resp.hitl_checkpoint_id}` để duyệt.")


if __name__ == "__main__":
    run_cli()
