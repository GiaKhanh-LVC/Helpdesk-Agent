"""Validate routing output and provide a safe deterministic fallback."""

from __future__ import annotations

import json
import re
from typing import Any

from src.core.contracts import IntentSchema, RouteType
from src.security_memory.injection_guard import check_injection

_ORDER = re.compile(r"(?i)\b(?:order[_ -]?id|mã đơn(?: hàng)?|đơn hàng)\s*[:#-]?\s*([A-Z0-9][A-Z0-9_-]{3,})")
_PRODUCT = re.compile(r"(?i)\b(?:sku|product[_ -]?id|mã sản phẩm)\s*[:#-]?\s*([A-Z0-9][A-Z0-9_-]{2,})")
_PHONE = re.compile(r"(?<!\d)(?:\+?84|0)(?:[ .-]?\d){9,10}(?!\d)")
_ORDER_TERMS = ("đơn hàng", "giao hàng", "vận chuyển", "hoàn tiền", "trả hàng", "đổi trả", "tồn kho", "order", "refund", "return", "inventory", "cancel")
_POLICY_TERMS = ("chính sách", "bảo hành", "điều kiện", "phí", "bao lâu", "faq", "policy", "warranty", "voucher", "membership")


def parse_intent(payload: str | dict[str, Any]) -> IntentSchema:
    """Validate model output; reject malformed or unexpected routes."""
    if isinstance(payload, str):
        payload = json.loads(payload)
    if not isinstance(payload, dict):
        raise ValueError("intent payload must be an object")
    return IntentSchema(**payload)


def route_message(message: str) -> IntentSchema:
    """Route common helpdesk requests without an LLM call."""
    if not message.strip():
        return IntentSchema(route=RouteType.HANDOFF, intent="empty_message", confidence=0)
    guard = check_injection(message)
    if not guard.is_safe:
        return IntentSchema(route=RouteType.BLOCKED, intent=guard.matched_rule or "prompt_injection", confidence=1)
    lower = message.lower()
    order = _ORDER.search(message)
    product = _PRODUCT.search(message)
    phone = _PHONE.search(message)
    if any(term in lower for term in _ORDER_TERMS) or order or product:
        route = RouteType.ORDER_RETURN
        intent = "order_return"
    elif any(term in lower for term in _POLICY_TERMS):
        route = RouteType.POLICY
        intent = "policy_question"
    else:
        route = RouteType.HANDOFF
        intent = "unknown"
    return IntentSchema(route=route, intent=intent, order_id=order.group(1) if order else None,
                        product_id=product.group(1) if product else None,
                        phone=phone.group(0) if phone else None,
                        confidence=0.8 if route != RouteType.HANDOFF else 0.3)
