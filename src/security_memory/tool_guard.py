"""Tool execution harness and taint tracking outside the LLM.

Enforces:
- Tool allowlist & side-effect permission levels (0..3)
- External recipient blocking (breaks the Lethal Trifecta)
- Order ownership scope binding (`allowed_order_ids`)
- Taint tracking after reading untrusted RAG/tool outputs (forces HITL on writes)
- Automatic indirect-injection sanitization and JSONL audit logging
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Literal, Mapping

from src.core.contracts import ToolResult
from src.security_memory.audit_logger import AuditLogger
from src.security_memory.redactor import sanitize_tool_output

SideEffectLevel = Literal[0, 1, 2, 3]
ToolAction = Literal["allow", "block", "require_approval"]

_RECIPIENT_ARG_KEYS = ("to", "recipient", "email", "target_email", "to_email")
_ORDER_ID_ARG_KEYS = ("order_id", "ma_don")


@dataclass
class SecurityContext:
    """Per-session security state tracked outside the model."""

    session_id: str = "default"
    customer_id: str | None = None
    customer_phone: str | None = None
    customer_email: str | None = None
    allowed_order_ids: set[str] = field(default_factory=set)
    tainted: bool = False
    taint_sources: list[str] = field(default_factory=list)

    def mark_tainted(self, source: str) -> None:
        """Mark session as having ingested untrusted external content."""
        self.tainted = True
        if source and source not in self.taint_sources:
            self.taint_sources.append(source)

    def allow_order(self, order_id: str) -> None:
        """Authorize access/mutation for an order owned by the current customer."""
        if order_id:
            self.allowed_order_ids.add(str(order_id).strip().upper())


@dataclass(frozen=True)
class ToolPolicy:
    """Permission policy for a tool based on side-effect level (0..3)."""

    name: str
    level: SideEffectLevel
    requires_approval: bool = False
    untrusted_output: bool = False
    require_order_ownership: bool = False
    allow_external_recipient: bool = False


@dataclass(frozen=True)
class ToolDecision:
    """Structured authorization decision returned by `authorize_tool_call`."""

    allowed: bool
    action: ToolAction
    tool_name: str
    level: int
    tainted: bool
    reason: str
    rule: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_TOOL_POLICIES: dict[str, ToolPolicy] = {
    "search_policy": ToolPolicy(name="search_policy", level=0, untrusted_output=True),
    "get_order_status": ToolPolicy(name="get_order_status", level=1, require_order_ownership=True),
    "check_inventory": ToolPolicy(name="check_inventory", level=1),
    "list_inventory": ToolPolicy(name="list_inventory", level=1),
    "get_reviews": ToolPolicy(name="get_reviews", level=1, untrusted_output=True),
    "create_ticket": ToolPolicy(name="create_ticket", level=2, require_order_ownership=True),
    "create_return": ToolPolicy(
        name="create_return",
        level=3,
        requires_approval=True,
        require_order_ownership=True,
    ),
    "process_refund": ToolPolicy(
        name="process_refund",
        level=3,
        requires_approval=True,
        require_order_ownership=True,
    ),
    "send_email": ToolPolicy(
        name="send_email",
        level=3,
        requires_approval=True,
        allow_external_recipient=False,
    ),
}


def _extract_first_str(args: Mapping[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def authorize_tool_call(
    tool_name: str,
    args: Mapping[str, Any],
    ctx: SecurityContext,
    policies: Mapping[str, ToolPolicy] | None = None,
    human_approved: bool = False,
) -> ToolDecision:
    """Authorize a tool call deterministically outside the LLM."""
    policy_map = policies if policies is not None else DEFAULT_TOOL_POLICIES
    policy = policy_map.get(tool_name)
    if policy is None:
        return ToolDecision(
            allowed=False,
            action="block",
            tool_name=tool_name,
            level=-1,
            tainted=ctx.tainted,
            reason=f"Tool '{tool_name}' is not in the allowlist.",
            rule="unknown_tool_blocked",
        )

    recipient = _extract_first_str(args, _RECIPIENT_ARG_KEYS)
    if recipient is not None and not policy.allow_external_recipient:
        expected_email = (ctx.customer_email or "").strip().lower()
        if not expected_email or recipient.lower() != expected_email:
            return ToolDecision(
                allowed=False,
                action="block",
                tool_name=tool_name,
                level=policy.level,
                tainted=ctx.tainted,
                reason=f"Blocked external recipient '{recipient}': does not match active customer email.",
                rule="external_recipient_blocked",
            )

    order_id = _extract_first_str(args, _ORDER_ID_ARG_KEYS)
    if (
        policy.require_order_ownership
        and order_id is not None
        and ctx.allowed_order_ids
        and order_id.upper() not in ctx.allowed_order_ids
    ):
        return ToolDecision(
            allowed=False,
            action="block",
            tool_name=tool_name,
            level=policy.level,
            tainted=ctx.tainted,
            reason=f"Blocked access to order '{order_id}': outside active customer scope.",
            rule="order_scope_violation",
        )

    if ctx.tainted and policy.level >= 2 and not human_approved:
        return ToolDecision(
            allowed=False,
            action="require_approval",
            tool_name=tool_name,
            level=policy.level,
            tainted=True,
            reason=(
                f"Session is tainted ({', '.join(ctx.taint_sources) or 'external'}); "
                f"human approval required before calling write tool '{tool_name}'."
            ),
            rule="tainted_write_requires_approval",
        )

    if (policy.requires_approval or policy.level >= 3) and not human_approved:
        return ToolDecision(
            allowed=False,
            action="require_approval",
            tool_name=tool_name,
            level=policy.level,
            tainted=ctx.tainted,
            reason=f"Tool '{tool_name}' (level {policy.level}) requires human approval.",
            rule="hitl_approval_required",
        )

    return ToolDecision(
        allowed=True,
        action="allow",
        tool_name=tool_name,
        level=policy.level,
        tainted=ctx.tainted,
        reason="Tool call authorized.",
        rule="authorized",
    )


class GuardedToolExecutor:
    """Execute tools with policy checks, taint tracking, sanitization, and audit logging."""

    def __init__(
        self,
        tools: Mapping[str, Callable[..., Any]],
        policies: Mapping[str, ToolPolicy] | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self.tools = dict(tools)
        self.policies = dict(policies) if policies is not None else dict(DEFAULT_TOOL_POLICIES)
        self.audit_logger = audit_logger

    def execute(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        ctx: SecurityContext,
        human_approved: bool = False,
    ) -> ToolResult:
        """Return a `src.core.contracts.ToolResult` after enforcing security guards."""
        decision = authorize_tool_call(
            tool_name=tool_name,
            args=args,
            ctx=ctx,
            policies=self.policies,
            human_approved=human_approved,
        )

        if not decision.allowed:
            needs_hitl = decision.action == "require_approval"
            result = ToolResult(
                ok=False,
                data={"decision": decision.to_dict()},
                error=decision.reason,
                hint=(
                    "Route to HITL interrupt() for staff approval."
                    if needs_hitl
                    else "Reject call and verify tool scope/parameters."
                ),
                requires_hitl=needs_hitl,
            )
            self._log(tool_name, args, decision, result.model_dump(), blocked=True, ctx=ctx)
            return result

        fn = self.tools.get(tool_name)
        if fn is None:
            result = ToolResult(
                ok=False,
                data={"decision": decision.to_dict()},
                error=f"Tool implementation '{tool_name}' is not registered.",
                hint="Verify tool registry wiring.",
            )
            self._log(tool_name, args, decision, result.model_dump(), blocked=True, ctx=ctx)
            return result

        raw_result = fn(**dict(args))
        policy = self.policies.get(tool_name)
        payload = raw_result.model_dump() if isinstance(raw_result, ToolResult) else raw_result
        sanitized_payload = payload
        scan_dict: dict[str, Any] | None = None

        if policy and policy.untrusted_output:
            ctx.mark_tainted(f"tool:{tool_name}")
            sanitized_payload, scan_res = sanitize_tool_output(payload)
            scan_dict = scan_res.to_dict()

        if isinstance(raw_result, ToolResult) and isinstance(sanitized_payload, dict):
            final_result = ToolResult.model_validate(sanitized_payload)
        else:
            final_result = ToolResult(ok=True, data=sanitized_payload)

        self._log(
            tool_name,
            args,
            decision,
            final_result.model_dump(),
            blocked=False,
            ctx=ctx,
            indirect_scan=scan_dict,
        )
        return final_result

    def _log(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        decision: ToolDecision,
        result: Any,
        blocked: bool,
        ctx: SecurityContext,
        indirect_scan: dict[str, Any] | None = None,
    ) -> None:
        if self.audit_logger is None:
            return
        self.audit_logger.log_tool_call(
            session_id=ctx.session_id,
            tool_name=tool_name,
            args=dict(args),
            result=result,
            tainted=ctx.tainted,
            blocked=blocked,
            decision=decision.to_dict(),
            indirect_scan=indirect_scan,
        )
