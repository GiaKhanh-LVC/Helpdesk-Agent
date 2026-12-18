import re
from pathlib import Path
from threading import Lock

from src.core.config import DATA_DIR
from src.core.contracts import ChatResponse, RouteType
from src.llm_eval.llm_core import LLMCore, RoutingPolicy, build_prefix
from src.llm_eval.integration import PolicyBackend, RagUnavailable, agent_adapter
from src.llm_eval.policy_reviewer import handoff, review_policy, review_tool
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

    def policy(self, message, history, trace):
        query = redact_text(message)
        chunks = self.retrieve(query)
        if not chunks:
            return handoff()
        from src.rag_cache.citation_checker import verify_citations
        evidence = evidence_lines(query, chunks)
        cache = self.backend.cache if not history and message == query else None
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
        intent = route_message(request.message)
        trace["intent"] = intent.route.value
        session = (request.session_id, request.user_id)
        history = self.memory.load(*session).history
        response = handoff()
        if intent.route == RouteType.POLICY:
            try:
                response = self.policy(request.message, history, trace)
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
        self.memory.add_message(*session, "user", redact_text(request.message))
        self.memory.add_message(*session, "assistant", redact_text(response.reply))
        return response
