"""Validate routing output using a 3-tier cascade:
Tier 0: Injection guard -> immediate BLOCKED (0 LLM calls).
Tier 1: Regex entity extraction + Rule scoring fast-path (0 LLM calls when confident).
Tier 2: Optional LLM structured output validated via Pydantic with up to 2 retries.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from pydantic import ValidationError

from src.core.contracts import IntentSchema, RouteType
from src.security_memory.injection_guard import check_injection, normalize_text

_ORDER = re.compile(
    r"(?i)(?:\b(ORD-[A-Z0-9_-]+)\b"
    r"|\b(?:order[_ -]?id|mã đơn(?: hàng)?|đơn(?: hàng)?)\s*[:#-]?\s*((?=[A-Z0-9_-]*\d)[A-Z0-9][A-Z0-9_-]{3,}))"
)
_PRODUCT = re.compile(
    r"(?i)(?:\b(SP\d+)\b"
    r"|\b(?:sku|product[_ -]?id|mã sản phẩm)\s*[:#-]?\s*([A-Z0-9][A-Z0-9_-]{2,}))"
)
_PHONE = re.compile(r"(?<!\d)(?:\+?84|0)(?:3|5|7|8|9)(?:[ .-]?\d){8}(?!\d)")

_ACTION_TERMS = (
    "kiem tra don",
    "tra cuu don",
    "tra don",
    "xem don hang",
    "don hang cua toi",
    "toi co don hang gi",
    "dang o dau",
    "con hang",
    "het hang",
    "ton kho",
    "kiem kho",
    "nhung san pham nao",
    "danh sach san pham",
    "ban nhung gi",
    "co san pham gi",
    "san pham nao",
    "tao ticket",
    "ticket",
    "yeu cau hoan tien",
    "xin hoan tien",
    "muon hoan tien",
    "hoan tien giup",
    "yeu cau tra hang",
    "muon tra hang",
    "tao yeu cau tra",
    "huy don giup",
    "in stock",
    "inventory",
)
_POLICY_TERMS = (
    # Chung
    "chinh sach",
    "quy dinh",
    "dieu kien",
    "bao nhieu",
    "bao lau",
    "duoc khong",
    "faq",
    "policy",
    "warranty",
    # 01 Đổi trả & Hoàn tiền
    "thoi han doi tra",
    "thoi gian hoan tien",
    "boc seal",
    "nguyen seal",
    "tem niem phong",
    "thay doi y dinh",
    "phi hoan tra",
    "the tin dung",
    "vi dien tu",
    # 02 Vận chuyển & Giao hàng
    "freeship",
    "mien phi van chuyen",
    "phi van chuyen",
    "phi ship",
    "giao hoa toc",
    "giao tieu chuan",
    "thoi gian giao hang",
    "dong kiem",
    "kiem tra ngoai quan",
    "duoc mo",
    "cam dien",
    "dung thu",
    # 03 Bảo hành
    "bao hanh",
    "1 doi 1",
    "tem bao hanh",
    "tu choi bao hanh",
    "sua chua",
    "bao hanh dien tu",
    # 04 Thanh toán & VAT ("vat" tách riêng có dấu ở _ACCENT_SENSITIVE_POLICY_RE)
    "thanh toan",
    "phuong thuc thanh toan",
    "tra gop",
    "chuyen khoan",
    "vietqr",
    "qr pay",
    "momo",
    "zalopay",
    "vnpay",
    "cod",
    "visa",
    "mastercard",
    "jcb",
    "hoa don",
    "xuat hoa don",
    "ma so thue",
    # 05 Hủy đơn hàng
    "khi nao duoc huy",
    "huy truc tiep",
    "tu choi nhan hang",
    "chinh sach huy",
    # 06 Thành viên, Voucher & Tổng đài
    "khach hang than thiet",
    "hang bac",
    "hang vang",
    "hang kim cuong",
    "silver",
    "gold",
    "diamond",
    "ma giam gia",
    "voucher",
    "flash sale",
    "gio lam viec",
    "tong dai",
    "ngoai gio",
    "membership",
)
_HANDOFF_TERMS = (
    "noi chuyen truc tiep",
    "gap quan ly",
    "nhan vien quan ly",
    "gap nguoi that",
    "talk to human",
)


def _compile_terms(terms: tuple[str, ...]) -> re.Pattern[str]:
    ordered = sorted(terms, key=len, reverse=True)
    return re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in ordered) + r")(?!\w)")


_ACTION_RE = _compile_terms(_ACTION_TERMS)
_POLICY_RE = _compile_terms(_POLICY_TERMS)
_HANDOFF_RE = _compile_terms(_HANDOFF_TERMS)
_ACCENT_SENSITIVE_POLICY_RE = re.compile(r"(?<!\w)vat(?!\w)")
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*([\s\S]*?)\s*```\s*$", re.IGNORECASE)


def _extract_order_id(message: str) -> str | None:
    match = _ORDER.search(message)
    if not match:
        return None
    return (match.group(1) or match.group(2)).upper()


def _extract_product_id(message: str) -> str | None:
    match = _PRODUCT.search(message)
    if not match:
        return None
    return (match.group(1) or match.group(2)).upper()


def _extract_phone(message: str) -> str | None:
    match = _PHONE.search(message)
    return match.group(0) if match else None


def _score_routes(
    folded: str,
    order_id: str | None,
    product_id: str | None,
    normalized: str = "",
) -> tuple[RouteType, float, bool]:
    """Score candidate routes deterministically; return `(route, confidence, is_confident)`."""
    scores: dict[RouteType, int] = {
        RouteType.ORDER_RETURN: 0,
        RouteType.POLICY: 0,
        RouteType.HANDOFF: 0,
    }

    if order_id or product_id:
        scores[RouteType.ORDER_RETURN] += 3
    if _ACTION_RE.search(folded):
        scores[RouteType.ORDER_RETURN] += 2
    if _POLICY_RE.search(folded) or _ACCENT_SENSITIVE_POLICY_RE.search(normalized or folded):
        scores[RouteType.POLICY] += 2
    if _HANDOFF_RE.search(folded):
        scores[RouteType.HANDOFF] += 3

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    best_route, best_score = ranked[0]
    second_score = ranked[1][1]

    if best_score == 0:
        return RouteType.HANDOFF, 0.3, False

    margin = best_score - second_score
    is_confident = best_score >= 2 and margin >= 2
    confidence = 0.9 if is_confident else 0.5
    return best_route, confidence, is_confident


def parse_intent(payload: str | dict[str, Any]) -> IntentSchema:
    """Validate model output; strip markdown code fences and reject malformed routes."""
    if isinstance(payload, str):
        text = payload.strip()
        fence = _CODE_FENCE_RE.match(text)
        if fence:
            text = fence.group(1).strip()
        payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("intent payload must be an object")
    return IntentSchema(**payload)


def _route_with_llm(
    message: str,
    llm_fn: Callable[[str], str],
    max_retries: int = 2,
) -> IntentSchema | None:
    """Call LLM for structured IntentSchema output; retry up to `max_retries` times on invalid schema."""
    error_hint = ""
    for _ in range(max_retries + 1):
        prompt = (
            "Phân loại tin nhắn khách hàng và chỉ trả về JSON đúng schema "
            "{route: 'policy'|'order_return'|'handoff', intent, order_id, product_id, phone, confidence}.\n"
            f"Tin nhắn: {message}\n{error_hint}"
        )
        raw = llm_fn(prompt)
        try:
            return parse_intent(raw)
        except (ValueError, ValidationError) as exc:
            error_hint = f"Lần trước sai schema ({exc}). Hãy chỉ trả JSON hợp lệ."
    return None


def route_message(
    message: str,
    llm_fn: Callable[[str], str] | None = None,
    *,
    max_retries: int = 2,
) -> IntentSchema:
    """Route helpdesk requests via Tier 0 (guard) -> Tier 1 (regex + scoring) -> Tier 2 (LLM + Pydantic)."""
    if not message.strip():
        return IntentSchema(route=RouteType.HANDOFF, intent="empty_message", confidence=0.0)

    # Tier 0: Injection Guard
    guard = check_injection(message)
    if not guard.is_safe:
        return IntentSchema(
            route=RouteType.BLOCKED,
            intent=guard.matched_rule or "prompt_injection",
            confidence=1.0,
        )

    # Tier 1: Regex + Rule Scoring fast-path
    order_id = _extract_order_id(message)
    product_id = _extract_product_id(message)
    phone = _extract_phone(message)
    normalized, folded = normalize_text(message)
    route, confidence, is_confident = _score_routes(folded, order_id, product_id, normalized=normalized)

    if is_confident or llm_fn is None:
        intent = route.value if route != RouteType.HANDOFF else "handoff"
        return IntentSchema(
            route=route,
            intent=intent,
            order_id=order_id,
            product_id=product_id,
            phone=phone,
            confidence=confidence,
        )

    # Tier 2: Ambiguous message -> LLM structured output with Pydantic retry
    llm_result = _route_with_llm(message, llm_fn, max_retries=max_retries)
    if llm_result is None:
        return IntentSchema(
            route=RouteType.HANDOFF,
            intent="schema_retry_exhausted",
            order_id=order_id,
            product_id=product_id,
            phone=phone,
            confidence=0.0,
        )

    return llm_result.model_copy(
        update={
            "order_id": llm_result.order_id or order_id,
            "product_id": llm_result.product_id or product_id,
            "phone": llm_result.phone or phone,
        }
    )