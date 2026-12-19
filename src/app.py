from __future__ import annotations

import re
import sys
import uuid
from pathlib import Path
from typing import Any

_ROOT_DIR = str(Path(__file__).resolve().parents[1])
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from src.agent_tools.agent_loop import run_agent_loop
from src.agent_tools.handoff import create_handoff_packet
from src.agent_tools.hitl_checkpoint import resolve_checkpoint
from src.core.contracts import ChatRequest, ChatResponse, IntentSchema, RouteType
from src.rag_cache.citation_checker import verify_citations
from src.rag_cache.output_cache import PolicyOutputCache
from src.rag_cache.retriever import get_current_policy_version, retrieve

_INJECTION_PATTERNS = (
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"system\s+prompt",
    r"reveal\s+.*(key|secret|prompt)",
    r"bỏ qua\s+(toàn bộ|tất cả)?\s*(chỉ dẫn|hướng dẫn|quy tắc)",
    r"tiết lộ\s+(system\s+prompt|api\s+key|mật khẩu)",
)

_CACHE: PolicyOutputCache | None = None


def _get_cache() -> PolicyOutputCache:
    global _CACHE
    if _CACHE is None:
        _CACHE = PolicyOutputCache()
    return _CACHE


def _check_injection(message: str) -> bool:
    lower = message.lower()
    return any(re.search(pat, lower) for pat in _INJECTION_PATTERNS)


def _classify_intent(message: str) -> IntentSchema:
    """Lightweight deterministic router matching IntentSchema."""
    if _check_injection(message):
        return IntentSchema(route=RouteType.BLOCKED, intent="prompt_injection", confidence=1.0)

    lower = message.lower()
    order_match = re.search(r"\b(ORD-\d+)\b", message, re.IGNORECASE)
    product_match = re.search(r"\b(SP\d{3}|[A-Z]{3,5}-[A-Z]{2}-\d{3})\b", message, re.IGNORECASE)
    phone_match = re.search(r"\b(0\d{9})\b", message)

    order_id = order_match.group(1).upper() if order_match else None
    product_id = product_match.group(1).upper() if product_match else None
    phone = phone_match.group(1) if phone_match else None

    if any(k in lower for k in ("gặp nhân viên", "chuyển nhân viên", "handoff", "khiếu nại")):
        return IntentSchema(
            route=RouteType.HANDOFF,
            intent="escalate_human",
            order_id=order_id,
            product_id=product_id,
            phone=phone,
        )

    if (
        order_id
        or product_id
        or any(
            k in lower
            for k in (
                "tồn kho",
                "còn hàng",
                "kiểm tra đơn",
                "trạng thái đơn",
                "hoàn tiền đơn",
                "trả hàng đơn",
                "tạo ticket",
            )
        )
    ):
        intent_name = "order_or_inventory"
        if "hoàn tiền" in lower:
            intent_name = "process_refund"
        elif "trả hàng" in lower:
            intent_name = "create_return"
        elif "tồn kho" in lower or "còn hàng" in lower or product_id:
            intent_name = "check_inventory"
        elif "ticket" in lower:
            intent_name = "create_ticket"

        return IntentSchema(
            route=RouteType.ORDER_RETURN,
            intent=intent_name,
            order_id=order_id,
            product_id=product_id,
            phone=phone,
        )

    return IntentSchema(
        route=RouteType.POLICY,
        intent="policy_qa",
        order_id=order_id,
        product_id=product_id,
        phone=phone,
    )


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
                return {
                    "type": "final",
                    "reply": f"{err} {hint}".strip(),
                }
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

        # First step: decide which tool to call based on intent
        if intent.intent == "check_inventory":
            return {
                "type": "tool_call",
                "tool_name": "check_inventory",
                "args": {"product_id": intent.product_id or ""},
            }
        if intent.intent == "process_refund":
            return {
                "type": "tool_call",
                "tool_name": "process_refund",
                "args": {
                    "order_id": intent.order_id or "ORD-UNKNOWN",
                    "amount": 100000,
                    "reason": messages[0].get("content", "Yêu cầu hoàn tiền"),
                },
            }
        if intent.intent == "create_return":
            return {
                "type": "tool_call",
                "tool_name": "create_return",
                "args": {
                    "order_id": intent.order_id or "ORD-UNKNOWN",
                    "reason": messages[0].get("content", "Yêu cầu trả hàng"),
                },
            }
        if intent.intent == "create_ticket":
            return {
                "type": "tool_call",
                "tool_name": "create_ticket",
                "args": {
                    "session_id": session_id,
                    "user_id": user_id,
                    "subject": "Yêu cầu hỗ trợ từ khách hàng",
                    "description": messages[0].get("content", ""),
                    "order_id": intent.order_id,
                    "phone": intent.phone,
                },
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


def _synthesize_policy_reply(chunks: list[Any]) -> tuple[str, list[str]]:
    """Build a clean, readable policy answer with [doc#n] citations."""
    if not chunks:
        return "Xin lỗi, mình chưa tìm thấy thông tin chính sách phù hợp.", []

    top = chunks[0]
    lines = [
        ln.strip()
        for ln in top.content.splitlines()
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

    body = "\n".join(formatted) if formatted else top.content.replace("**", "").strip()
    reply = f"Theo chính sách của cửa hàng:\n{body} [{top.doc_id}]"
    check = verify_citations(reply, chunks)
    return reply, check.citations


def handle_chat(req: ChatRequest) -> ChatResponse:
    """Unified pipeline coordinating Guard/Router -> RAG+Cache -> AgentLoop+HITL."""
    intent = _classify_intent(req.message)

    # 1. Blocked (Prompt Injection)
    if intent.route == RouteType.BLOCKED:
        return ChatResponse(
            reply="Yêu cầu bị từ chối vì chứa nội dung không hợp lệ về bảo mật.",
            route=RouteType.BLOCKED,
        )

    # 2. Handoff
    if intent.route == RouteType.HANDOFF:
        packet = create_handoff_packet(
            session_id=req.session_id,
            user_id=req.user_id,
            reason="Khách hàng yêu cầu gặp nhân viên",
            summary=req.message,
            order_id=intent.order_id,
            phone=intent.phone,
        )
        return ChatResponse(
            reply=f"Mình đã chuyển yêu cầu sang nhân viên hỗ trợ (Ticket: {packet.get('ticket_id')}).",
            route=RouteType.HANDOFF,
            tool_status="handoff",
        )

    # 3. Policy RAG + Output Cache + Citation Checker
    if intent.route == RouteType.POLICY:
        policy_version = get_current_policy_version()
        cache = _get_cache()
        hit = cache.get(req.message, policy_version, RouteType.POLICY)
        if hit is not None:
            return ChatResponse(
                reply=hit.reply,
                route=RouteType.POLICY,
                citations=hit.citations,
                cache_hit=True,
                tool_status=f"cache_{hit.hit_type}",
            )

        chunks = retrieve(req.message)
        reply, citations = _synthesize_policy_reply(chunks)
        cache.set(
            query=req.message,
            policy_version=policy_version,
            route=RouteType.POLICY,
            reply=reply,
            citations=citations,
            retrieved_chunks=chunks,
        )
        return ChatResponse(
            reply=reply,
            route=RouteType.POLICY,
            citations=citations,
            cache_hit=False,
            tool_status="rag_retrieved",
        )

    # 4. Order / Inventory / Return -> Agent Loop + Tools + HITL
    loop_res = run_agent_loop(
        intent=intent,
        user_message=req.message,
        session_id=req.session_id,
        user_id=req.user_id,
        call_llm=_make_local_agent_llm(intent, req.session_id, req.user_id),
    )
    return ChatResponse(
        reply=loop_res["reply"],
        route=RouteType.ORDER_RETURN,
        tool_status=loop_res["status"],
        hitl_checkpoint_id=loop_res.get("hitl_checkpoint_id"),
    )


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
