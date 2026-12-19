from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.core.config import INVENTORY_FILE, LEDGER_FILE, ORDERS_FILE, TICKETS_FILE
from src.core.contracts import ToolResult

HIGH_IMPACT_TOOLS = {"process_refund", "create_return"}


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return [] if default is None else default
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return [] if default is None else default
    return json.loads(text)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# --- Lv 0-1: Read Tools ---

def get_order_status(order_id: str, orders_file: Path = ORDERS_FILE) -> ToolResult:
    if not order_id or not isinstance(order_id, str):
        return ToolResult(
            ok=False,
            error="Thiếu mã đơn hàng (order_id).",
            hint="Cung cấp order_id hợp lệ, ví dụ: ORD-1001.",
        )
    orders = _read_json(orders_file, default=[])
    for order in orders:
        if str(order.get("order_id", "")).upper() == order_id.strip().upper():
            return ToolResult(ok=True, data=order)
    return ToolResult(
        ok=False,
        error=f"Không tìm thấy đơn hàng '{order_id}'.",
        hint="Kiểm tra lại mã đơn hàng hoặc hỏi khách hàng xác nhận.",
    )


def check_inventory(product_id: str, inventory_file: Path = INVENTORY_FILE) -> ToolResult:
    if not product_id or not isinstance(product_id, str):
        return ToolResult(
            ok=False,
            error="Thiếu mã sản phẩm hoặc SKU.",
            hint="Cung cấp product_id (vd: SP001) hoặc sku (vd: ELEC-HP-001).",
        )
    query = product_id.strip().upper()
    items = _read_json(inventory_file, default=[])
    for item in items:
        if (
            str(item.get("product_id", "")).upper() == query
            or str(item.get("sku", "")).upper() == query
        ):
            return ToolResult(ok=True, data=item)
    return ToolResult(
        ok=False,
        error=f"Không tìm thấy sản phẩm '{product_id}' trong kho.",
        hint="Thử tìm theo mã SP001..SP012 hoặc SKU.",
    )


def list_inventory(inventory_file: Path = INVENTORY_FILE) -> ToolResult:
    """Liệt kê toàn bộ danh sách sản phẩm trong kho giả lập."""
    items = _read_json(inventory_file, default=[])
    return ToolResult(ok=True, data=items)


# --- Lv 2: Write Tool ---

def create_ticket(
    session_id: str,
    user_id: str,
    subject: str,
    description: str,
    order_id: str | None = None,
    phone: str | None = None,
    tickets_file: Path = TICKETS_FILE,
) -> ToolResult:
    if not subject or not subject.strip():
        return ToolResult(
            ok=False,
            error="Thiếu tiêu đề ticket (subject).",
            hint="Truyền subject mô tả ngắn gọn vấn đề.",
        )
    if not description or not description.strip():
        return ToolResult(
            ok=False,
            error="Thiếu nội dung chi tiết (description).",
            hint="Truyền description mô tả yêu cầu của khách.",
        )

    tickets = _read_json(tickets_file, default=[])
    ticket = {
        "ticket_id": f"TKT-{uuid.uuid4().hex[:8].upper()}",
        "session_id": session_id,
        "user_id": user_id,
        "order_id": order_id,
        "phone": phone,
        "subject": subject.strip(),
        "description": description.strip(),
        "status": "open",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    tickets.append(ticket)
    _write_json(tickets_file, tickets)
    return ToolResult(ok=True, data=ticket)


# --- Lv 3: High-Impact Tools (chỉ thực thi sau khi HITL Approve) ---

def process_refund(
    order_id: str,
    amount: float,
    reason: str,
    session_id: str = "",
    ledger_file: Path = LEDGER_FILE,
) -> ToolResult:
    if not order_id or amount <= 0 or not reason:
        return ToolResult(
            ok=False,
            error="Tham số hoàn tiền không hợp lệ.",
            hint="Cần order_id, amount > 0 và reason rõ ràng.",
        )
    ledger = _read_json(ledger_file, default=[])
    entry = {
        "ledger_id": f"LDG-{uuid.uuid4().hex[:8].upper()}",
        "type": "refund",
        "order_id": order_id,
        "amount": amount,
        "reason": reason,
        "session_id": session_id,
        "status": "committed",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    ledger.append(entry)
    _write_json(ledger_file, ledger)
    return ToolResult(ok=True, data=entry, requires_hitl=True)


def create_return(
    order_id: str,
    reason: str,
    items: list[str] | None = None,
    session_id: str = "",
    ledger_file: Path = LEDGER_FILE,
) -> ToolResult:
    if not order_id or not reason:
        return ToolResult(
            ok=False,
            error="Tham số trả hàng không hợp lệ.",
            hint="Cần order_id và reason rõ ràng.",
        )
    ledger = _read_json(ledger_file, default=[])
    entry = {
        "ledger_id": f"RET-{uuid.uuid4().hex[:8].upper()}",
        "type": "return",
        "order_id": order_id,
        "items": items or [],
        "reason": reason,
        "session_id": session_id,
        "status": "committed",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    ledger.append(entry)
    _write_json(ledger_file, ledger)
    return ToolResult(ok=True, data=entry, requires_hitl=True)


TOOL_REGISTRY = {
    "get_order_status": get_order_status,
    "check_inventory": check_inventory,
    "list_inventory": list_inventory,
    "create_ticket": create_ticket,
    "process_refund": process_refund,
    "create_return": create_return,
}

# Tool Contract đủ 4 thành phần (#4): description, input_schema, side_effect, error_contract
TOOL_CONTRACTS: dict[str, dict[str, Any]] = {
    "get_order_status": {
        "description": "Tra cứu trạng thái đơn hàng theo order_id từ dữ liệu giả lập data/orders.json.",
        "input_schema": {
            "type": "object",
            "properties": {"order_id": {"type": "string", "example": "ORD-1001"}},
            "required": ["order_id"],
        },
        "side_effect": {"level": 1, "type": "read_dynamic", "requires_hitl": False},
        "error_contract": {"ok": "bool", "error": "str | None", "hint": "str | None"},
    },
    "check_inventory": {
        "description": "Kiểm tra số lượng tồn kho theo product_id hoặc SKU từ data/inventory.json.",
        "input_schema": {
            "type": "object",
            "properties": {"product_id": {"type": "string", "example": "SP004"}},
            "required": ["product_id"],
        },
        "side_effect": {"level": 1, "type": "read_dynamic", "requires_hitl": False},
        "error_contract": {"ok": "bool", "error": "str | None", "hint": "str | None"},
    },
    "list_inventory": {
        "description": "Liệt kê toàn bộ sản phẩm hiện có trong data/inventory.json.",
        "input_schema": {"type": "object", "properties": {}, "required": []},
        "side_effect": {"level": 1, "type": "read_dynamic", "requires_hitl": False},
        "error_contract": {"ok": "bool", "error": "str | None", "hint": "str | None"},
    },
    "create_ticket": {
        "description": "Tạo phiếu hỗ trợ khách hàng mới và ghi vào data/tickets.json.",
        "input_schema": {
            "type": "object",
            "properties": {
                "session_id": {"type": "string"},
                "user_id": {"type": "string"},
                "subject": {"type": "string"},
                "description": {"type": "string"},
                "order_id": {"type": "string", "nullable": True},
                "phone": {"type": "string", "nullable": True},
            },
            "required": ["session_id", "user_id", "subject", "description"],
        },
        "side_effect": {"level": 2, "type": "write_low_risk", "requires_hitl": False},
        "error_contract": {"ok": "bool", "error": "str | None", "hint": "str | None"},
    },
    "process_refund": {
        "description": "Ghi giao dịch hoàn tiền giả lập vào data/ledger.json sau khi nhân viên duyệt HITL.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "amount": {"type": "number", "exclusiveMinimum": 0},
                "reason": {"type": "string"},
                "session_id": {"type": "string"},
            },
            "required": ["order_id", "amount", "reason"],
        },
        "side_effect": {"level": 3, "type": "write_high_impact", "requires_hitl": True},
        "error_contract": {"ok": "bool", "error": "str | None", "hint": "str | None"},
    },
    "create_return": {
        "description": "Tạo yêu cầu trả hàng giả lập trong data/ledger.json sau khi nhân viên duyệt HITL.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
                "reason": {"type": "string"},
                "items": {"type": "array", "items": {"type": "string"}},
                "session_id": {"type": "string"},
            },
            "required": ["order_id", "reason"],
        },
        "side_effect": {"level": 3, "type": "write_high_impact", "requires_hitl": True},
        "error_contract": {"ok": "bool", "error": "str | None", "hint": "str | None"},
    },
}
