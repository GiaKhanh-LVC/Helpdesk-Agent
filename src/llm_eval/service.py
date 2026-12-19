from datetime import date
import re
from pathlib import Path
from threading import Lock

from src.core.config import DATA_DIR
from src.core.contracts import ChatResponse, RouteType, UserFact
from src.llm_eval.llm_core import LLMCore, RoutingPolicy, build_prefix
from src.llm_eval.integration import PolicyBackend, RagUnavailable, agent_adapter
from src.llm_eval.policy_reviewer import handoff, review_policy, review_tool
from src.security_memory.injection_guard import check_injection, check_output_leak
from src.security_memory.memory_store import MemoryStore
from src.security_memory.redactor import redact_text, sanitize_tool_output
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
                 routing=RoutingPolicy(), data_dir=DATA_DIR, core=None):
        self.routing = routing
        data = Path(data_dir)
        self.memory = memory if memory is not None else MemoryStore(data / "memory")
        self.backend = PolicyBackend(data, cache=cache)
        self.retrieve = retriever or self.backend.retrieve
        self.core = core or LLMCore()
        self.generate = generator or self.core.generate
        self.agent = agent or agent_adapter(data, self.core)
        self.lock = Lock()

    def policy(self, message, history, trace, facts=None):
        query = redact_text(message)
        chunks = self.retrieve(query)
        if not chunks:
            return handoff()
        from src.rag_cache.citation_checker import verify_citations
        raw_evidence = evidence_lines(query, chunks)
        evidence = []
        tainted_fields = []
        tainted_reasons = []
        for chunk in raw_evidence:
            cleaned_content, scan = sanitize_tool_output(chunk.content)
            if not scan.clean:
                trace["tainted"] = True
                tainted_fields.append(chunk.doc_id)
                tainted_reasons.extend(scan.reasons)
            evidence.append(chunk.model_copy(update={"content": cleaned_content}))
        if tainted_fields:
            trace["indirect_scan"] = {
                "clean": False,
                "flagged_fields": tainted_fields,
                "reasons": list(dict.fromkeys(tainted_reasons)),
            }
        cache = self.backend.cache if not history and message == query and not trace.get("tainted") else None
        version = chunks[0].policy_version
        def review(text):
            if not verify_citations(text, chunks).is_valid:
                return handoff()
            return review_policy(text, evidence)
        if cache:
            hit = cache.get(query, version)
            if hit:
                response = review(hit.reply)
                if response.route == RouteType.POLICY:
                    trace["cache"] = hit.hit_type
                    return response.model_copy(update={"cache_hit": True})
        context = dict(message=query, history=history,
                       chunks=[dict(doc_id=c.doc_id, content=c.content) for c in evidence])
        if facts:
            context["facts"] = [
                f.model_dump() if hasattr(f, "model_dump") else f for f in facts
            ]
        complexity, reasons = self.routing.classify(context)
        trace.update(complexity=complexity, reasons=reasons)
        generation = self.generate(build_prefix(), context, complexity)
        trace["usage"] = generation
        response = review(generation.text)
        if cache and response.route == RouteType.POLICY:
            cache.set(query, version, response.route, response.reply, response.citations, chunks)
        return response

    def chat(self, request, trace=None):
        with self.lock:
            return self._chat(request, trace)

    def _chat(self, request, trace=None):
        trace = {} if trace is None else trace
        if not check_injection(request.message).is_safe:
            trace["intent"] = "blocked"
            return ChatResponse(route=RouteType.BLOCKED, reply="Yêu cầu bị chặn.")

        llm_fn = None
        if self.core.provider is not None:
            def _llm_router(prompt):
                return self.core.generate(
                    build_prefix(),
                    {"message": prompt, "history": []},
                    "low",
                ).text
            llm_fn = _llm_router

        intent = route_message(request.message, llm_fn=llm_fn)
        trace["intent"] = intent.route.value
        session = (request.session_id, request.user_id)
        user_ctx = self.memory.load(*session)
        raw_history = getattr(user_ctx, "history", [])
        raw_facts = getattr(user_ctx, "facts", [])
        history = raw_history if isinstance(raw_history, list) else []
        facts = raw_facts if isinstance(raw_facts, list) else []
        if facts:
            trace["facts_loaded"] = len(facts)

        if intent.order_id and hasattr(self.memory, "add_fact"):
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
            except (RagUnavailable, ValueError) as exc:
                trace["policy_error"] = str(exc)
        elif intent.route == RouteType.ORDER_RETURN and self.agent:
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

        if not check_output_leak(response.reply).is_safe:
            trace["output_leak_blocked"] = True
            response = handoff()

        self.memory.add_message(*session, "user", redact_text(request.message))
        self.memory.add_message(*session, "assistant", redact_text(response.reply))
        return response
