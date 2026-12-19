import re
from datetime import date
from inspect import signature
from pathlib import Path
from threading import Lock

from src.core.config import AUDIT_LOG_FILE, DATA_DIR
from src.core.contracts import ChatResponse, RouteType, UserFact
from src.llm_eval.integration import PolicyBackend, RagUnavailable, agent_adapter
from src.llm_eval.llm_core import LLMCore, ProviderUnavailable, RoutingPolicy, build_prefix
from src.llm_eval.policy_reviewer import handoff, review_policy, review_tool
from src.security_memory import injection_guard, redactor
from src.security_memory.audit_logger import log_event, log_guard_event
from src.security_memory.injection_guard import check_injection
from src.security_memory.memory_store import MemoryStore
from src.security_memory.redactor import redact_text
from src.security_memory.router_schema import route_message


def retrieve(query):
    """Public retrieval entry point backed by the team's hybrid index."""
    from src.rag_cache import retrieve as hybrid_retrieve
    return hybrid_retrieve(query)


def evidence_lines(query, chunks):
    terms = set(re.findall(r"\w+", query.casefold()))
    candidates = []
    for chunk in chunks:
        lines = chunk.content.removeprefix(f"[{chunk.doc_id}]").strip().splitlines()
        for line in lines:
            if not line.startswith("#") and line.strip():
                claim = line.removeprefix("- ").replace("**", "").strip()
                overlap = len(terms.intersection(re.findall(r"\w+", claim.casefold())))
                if overlap:
                    candidates.append((overlap, chunk.model_copy(update={"content": claim})))
    return [chunk for _, chunk in sorted(candidates, key=lambda item: -item[0])]


class Service:
    def __init__(self, memory=None, retriever=None, generator=None, agent=None, cache=True,
                 routing=RoutingPolicy(), data_dir=DATA_DIR, core=None, audit_log_path=None):
        self.routing = routing
        data = Path(data_dir)
        self.policies_dir = data / "policies"
        self.audit_log_path = (
            Path(audit_log_path)
            if audit_log_path is not None
            else (AUDIT_LOG_FILE if data.resolve() == DATA_DIR.resolve() else data / "audit.jsonl")
        )
        self.memory = memory if memory is not None else MemoryStore(data / "memory")
        self.backend = PolicyBackend(data, cache=cache)
        self.retrieve = retriever or self.backend.retrieve
        self.core = core or LLMCore()
        self.generate = generator or self.core.generate
        self.agent = agent or agent_adapter(data, self.core, audit_log_path=self.audit_log_path)
        self.user_locks = tuple(Lock() for _ in range(64))
        self.tool_lock = Lock()
        self.router_accepts_llm = "llm_fn" in signature(route_message).parameters

    def policy(self, message, history, trace, facts=None):
        query = redact_text(message)
        with self.backend.lock:
            chunks = self.retrieve(query)
            if not chunks:
                return handoff()
            index = self.backend.index
            version = chunks[0].policy_version
            evidence = evidence_lines(query, chunks)
            sanitize = getattr(redactor, "sanitize_tool_output", None)
            if sanitize:
                for pos, chunk in enumerate(evidence):
                    cleaned, scan = sanitize(chunk.content)
                    evidence[pos] = chunk.model_copy(update={"content": cleaned})
                    if not scan.clean:
                        trace["tainted"] = True
                        details = trace.setdefault("indirect_scan", {
                            "clean": False, "flagged_fields": [], "reasons": []})
                        details["flagged_fields"].append(chunk.doc_id)
                        details["reasons"] = list(dict.fromkeys(details["reasons"] + list(scan.reasons)))
            eligible = not history and not facts and message == query and not trace.get("tainted")
            cache = self.backend.cache if eligible else None
            hit = cache.get(query, version) if cache else None
            summary = self.backend.prefix_summaries if index is not None else None
        from src.rag_cache.citation_checker import verify_citations

        def review(text):
            if not verify_citations(text, chunks).is_valid:
                return handoff()
            return review_policy(text, evidence)

        if hit:
            response = review(hit.reply)
            if response.route == RouteType.POLICY:
                with self.backend.lock:
                    if index is not self.backend.index:
                        return handoff()
                trace["cache"] = hit.hit_type
                return response.model_copy(update={"cache_hit": True})
        context = dict(message=query, history=history,
                       chunks=[dict(doc_id=c.doc_id, content=c.content) for c in evidence])
        if facts:
            context["facts"] = [
                fact.model_dump() if hasattr(fact, "model_dump") else fact for fact in facts
            ]
        complexity, reasons = self.routing.classify(context)
        trace.update(complexity=complexity, reasons=reasons)
        prefix = build_prefix(policy_summaries=summary, policies_dir=self.policies_dir,
                              policy_version=version)
        generation = self.generate(prefix, context, complexity)
        trace["usage"] = generation
        response = review(generation.text)
        with self.backend.lock:
            if index is not self.backend.index:
                return handoff()
            if cache is not None and cache is self.backend.cache and response.route == RouteType.POLICY:
                cache.set(query, version, response.route, response.reply, response.citations, chunks)
        return response

    def chat(self, request, trace=None):
        with self.user_locks[hash(request.user_id) % len(self.user_locks)]:
            return self._chat(request, trace)

    def _chat(self, request, trace=None):
        trace = {} if trace is None else trace
        guard = check_injection(request.message)
        if not guard.is_safe:
            trace["intent"] = "blocked"
            log_guard_event(
                session_id=request.session_id,
                stage="input",
                guard_result=guard,
                sample_preview=request.message,
                path=self.audit_log_path,
            )
            log_event(
                "chat_turn",
                {
                    "session_id": request.session_id,
                    "user_id": request.user_id,
                    "route": RouteType.BLOCKED.value,
                    "tool": None,
                    "tainted": False,
                    "blocked": True,
                },
                path=self.audit_log_path,
            )
            return ChatResponse(route=RouteType.BLOCKED, reply="Yêu cầu bị chặn.")

        def llm_router(prompt):
            try:
                return self.core.generate(
                    build_prefix(policies_dir=self.policies_dir),
                    {"message": redact_text(prompt), "history": []},
                    "low",
                ).text
            except ProviderUnavailable:
                trace["router_error"] = "provider_unavailable"
                return ""

        if self.router_accepts_llm and self.core.provider is not None:
            intent = route_message(request.message, llm_fn=llm_router)
        else:
            intent = route_message(request.message)
        trace["intent"] = intent.route.value
        session = (request.session_id, request.user_id)
        user_context = self.memory.load(*session)
        raw_history = getattr(user_context, "history", [])
        raw_facts = getattr(user_context, "facts", [])
        history = raw_history if isinstance(raw_history, list) else []
        facts = raw_facts if isinstance(raw_facts, list) else []
        if facts:
            trace["facts_loaded"] = len(facts)
        if self.router_accepts_llm and intent.order_id and hasattr(self.memory, "add_fact"):
            self.memory.add_fact(
                *session,
                UserFact(
                    fact=f"recent_order_id={intent.order_id}",
                    source="user",
                    date=date.today().isoformat(),
                ),
            )
        response = handoff()
        if intent.route == RouteType.POLICY:
            try:
                response = self.policy(request.message, history, trace, facts=facts)
            except ProviderUnavailable:
                trace["policy_error"] = "provider_unavailable"
            except (RagUnavailable, ValueError) as exc:
                trace["policy_error"] = str(exc)
        elif intent.route == RouteType.ORDER_RETURN and self.agent:
            with self.tool_lock:
                name, result, checkpoint = self.agent(request, intent, history)
            trace["tool"] = name
            needs_approval = name in {"process_refund", "create_return"}
            mismatched = checkpoint and (checkpoint.session_id != request.session_id or checkpoint.tool_name != name)
            unapproved = needs_approval and not result.requires_hitl and result.ok and (
                not checkpoint or checkpoint.status != "approved")
            if not name or mismatched or unapproved:
                response = handoff()
            else:
                response = review_tool(result, checkpoint)
        leak_check = getattr(injection_guard, "check_output_leak", None)
        if leak_check:
            out_guard = leak_check(response.reply)
            if not out_guard.is_safe:
                trace["output_leak_blocked"] = True
                log_guard_event(
                    session_id=request.session_id,
                    stage="output",
                    guard_result=out_guard,
                    sample_preview=response.reply,
                    path=self.audit_log_path,
                )
                response = handoff()
        log_event(
            "chat_turn",
            {
                "session_id": request.session_id,
                "user_id": request.user_id,
                "route": response.route.value,
                "intent": trace.get("intent"),
                "tool": trace.get("tool"),
                "tool_status": response.tool_status,
                "hitl_checkpoint_id": response.hitl_checkpoint_id,
                "tainted": bool(trace.get("tainted")),
                "cache_hit": response.cache_hit,
                "output_leak_blocked": bool(trace.get("output_leak_blocked")),
            },
            path=self.audit_log_path,
        )
        self.memory.add_message(*session, "user", redact_text(request.message))
        self.memory.add_message(*session, "assistant", redact_text(response.reply))
        return response
