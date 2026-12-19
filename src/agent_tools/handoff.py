from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from src.core.config import TICKETS_FILE
from src.agent_tools.local_tools import create_ticket


def create_handoff_packet(
    session_id: str,
    user_id: str,
    reason: str,
    summary: str,
    order_id: str | None = None,
    phone: str | None = None,
    tickets_file: Path = TICKETS_FILE,
) -> dict[str, Any]:
    """Tạo gói chuyển nhân viên thật kèm tóm tắt hội thoại và ticket."""
    ticket_res = create_ticket(
        session_id=session_id,
        user_id=user_id,
        subject=f"[Handoff] {reason}",
        description=summary,
        order_id=order_id,
        phone=phone,
        tickets_file=tickets_file,
    )
    return {
        "handoff_id": f"HND-{uuid.uuid4().hex[:8].upper()}",
        "status": "escalated",
        "session_id": session_id,
        "user_id": user_id,
        "reason": reason,
        "summary": summary,
        "ticket": ticket_res.data if ticket_res.ok else None,
    }
