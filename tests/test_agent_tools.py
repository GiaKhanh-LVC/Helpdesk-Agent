import json
from pathlib import Path

from src.core.contracts import IntentSchema, RouteType
from src.agent_tools.local_tools import check_inventory, create_ticket, get_order_status
from src.agent_tools.hitl_checkpoint import resolve_checkpoint
from src.agent_tools.agent_loop import run_agent_loop


def test_local_read_and_write_tools(tmp_path: Path):
    orders_file = tmp_path / "orders.json"
    orders_file.write_text(
        json.dumps([{"order_id": "ORD-1001", "status": "shipping", "total": 500000}]),
        encoding="utf-8",
    )
    res_ok = get_order_status("ORD-1001", orders_file=orders_file)
    assert res_ok.ok is True
    assert res_ok.data["status"] == "shipping"

    res_missing = get_order_status("ORD-9999", orders_file=orders_file)
    assert res_missing.ok is False

    inv_file = tmp_path / "inventory.json"
    inv_file.write_text(
        json.dumps([{"product_id": "SP001", "sku": "ELEC-HP-001", "stock": 18}]),
        encoding="utf-8",
    )
    inv_res = check_inventory("SP001", inventory_file=inv_file)
    assert inv_res.ok is True
    assert inv_res.data["stock"] == 18

    tickets_file = tmp_path / "tickets.json"
    bad_ticket = create_ticket("S1", "U1", "", "desc", tickets_file=tickets_file)
    assert bad_ticket.ok is False
    assert bad_ticket.hint is not None

    good_ticket = create_ticket("S1", "U1", "Hỗ trợ VAT", "Xuất hóa đơn", tickets_file=tickets_file)
    assert good_ticket.ok is True
    assert good_ticket.data["ticket_id"].startswith("TKT-")


def test_hitl_approve_and_reject(tmp_path: Path):
    cp_file = tmp_path / "checkpoints.json"
    ledger_file = tmp_path / "ledger.json"
    tickets_file = tmp_path / "tickets.json"
    intent = IntentSchema(route=RouteType.ORDER_RETURN, intent="refund", order_id="ORD-1003")

    def mock_llm_refund(_messages):
        return {
            "type": "tool_call",
            "tool_name": "process_refund",
            "args": {"order_id": "ORD-1003", "amount": 500000, "reason": "Hàng lỗi"},
        }

    # 1. Chạy loop -> phải dừng ở HITL
    res = run_agent_loop(
        intent=intent,
        user_message="Hoàn tiền đơn ORD-1003",
        session_id="S006",
        user_id="U006",
        call_llm=mock_llm_refund,
        checkpoint_file=cp_file,
        tickets_file=tickets_file,
    )
    assert res["status"] == "waiting_hitl"
    cp_id = res["hitl_checkpoint_id"]

    # 2. Approve -> ghi ledger.json
    approved = resolve_checkpoint(cp_id, "approved", checkpoint_file=cp_file, ledger_file=ledger_file)
    assert approved["ok"] is True
    assert approved["status"] == "approved"
    ledger_data = json.loads(ledger_file.read_text(encoding="utf-8"))
    assert len(ledger_data) == 1
    assert ledger_data[0]["order_id"] == "ORD-1003"

    # 3. Tạo checkpoint khác và Reject -> không ghi thêm vào ledger.json
    res2 = run_agent_loop(
        intent=intent,
        user_message="Hoàn tiền đơn ORD-1004",
        session_id="S007",
        user_id="U007",
        call_llm=mock_llm_refund,
        checkpoint_file=cp_file,
        tickets_file=tickets_file,
    )
    rejected = resolve_checkpoint(
        res2["hitl_checkpoint_id"], "rejected", checkpoint_file=cp_file, ledger_file=ledger_file
    )
    assert rejected["ok"] is True
    assert rejected["status"] == "rejected"
    assert len(json.loads(ledger_file.read_text(encoding="utf-8"))) == 1


def test_loop_detector_triggers_handoff(tmp_path: Path):
    tickets_file = tmp_path / "tickets.json"
    intent = IntentSchema(route=RouteType.ORDER_RETURN, intent="check_inventory")

    def mock_llm_loop(_messages):
        return {"type": "tool_call", "tool_name": "check_inventory", "args": {"product_id": "SP001"}}

    res = run_agent_loop(
        intent=intent,
        user_message="Kiểm tra SP001",
        session_id="S_LOOP",
        user_id="U_LOOP",
        call_llm=mock_llm_loop,
        tickets_file=tickets_file,
    )
    assert res["status"] == "handoff"
    assert res["handoff"]["status"] == "escalated"
