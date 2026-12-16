from __future__ import annotations

from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field


class RouteType(str, Enum):
    POLICY = "policy"
    ORDER_RETURN = "order_return"
    HANDOFF = "handoff"
    BLOCKED = "blocked"


class GuardResult(BaseModel):
    is_safe: bool
    reason: str | None = None
    matched_rule: str | None = None


class UserFact(BaseModel):
    fact: str
    source: str
    date: str


class UserContext(BaseModel):
    session_id: str
    user_id: str
    history: list[dict[str, str]] = Field(default_factory=list)
    facts: list[UserFact] = Field(default_factory=list)


class IntentSchema(BaseModel):
    route: RouteType
    intent: str
    order_id: str | None = None
    product_id: str | None = None
    phone: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class RetrievedChunk(BaseModel):
    doc_id: str  # ví dụ: "doc#1"
    source_file: str
    content: str
    score: float
    policy_version: str


class ToolResult(BaseModel):
    ok: bool
    data: Any = None
    error: str | None = None
    hint: str | None = None
    requires_hitl: bool = False


class HITLRequest(BaseModel):
    checkpoint_id: str
    session_id: str
    tool_name: str
    tool_args: dict[str, Any]
    reason: str
    status: Literal["pending", "approved", "rejected"] = "pending"


class ChatRequest(BaseModel):
    session_id: str
    user_id: str
    message: str


class ChatResponse(BaseModel):
    reply: str
    route: RouteType
    citations: list[str] = Field(default_factory=list)
    tool_status: str | None = None
    hitl_checkpoint_id: str | None = None
    cache_hit: bool = False
