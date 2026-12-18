import re
from functools import lru_cache

from src.core.config import POLICIES_DIR
from src.core.contracts import ChatResponse, RetrievedChunk, RouteType
from src.llm_eval.llm_core import RoutingPolicy, build_prefix, generate
from src.llm_eval.policy_reviewer import handoff, review_policy, review_tool
from src.security_memory.injection_guard import check_injection
from src.security_memory.memory_store import MemoryStore
from src.security_memory.redactor import redact_text
from src.security_memory.router_schema import route_message


def words(text):
    return set(re.findall(r"\w+", text.casefold()))


def retrieve(query):
    """Offline lexical baseline over individual policy statements."""
    terms = words(query)
    matches = []
    for path in sorted(POLICIES_DIR.glob("*.md")):
        title = ""
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith("# "):
                title = line
            elif line.startswith("- "):
                content = line[2:].replace("**", "")
                tokens = words(content)
                score = len(terms & tokens) + 0.4 * len(terms & words(title))
                if score:
                    matches.append((score, path.name, content))
    return [RetrievedChunk(doc_id=f"doc#{i}", source_file=name, content=line,
                           score=score, policy_version="local")
            for i, (score, name, line) in enumerate(sorted(matches, reverse=True)[:3], 1)]


class Service:
    def __init__(self, memory=None, retriever=retrieve, generator=generate, agent=None, cache=True,
                 routing=RoutingPolicy()):
        self.routing = routing
        self.memory = memory if memory is not None else MemoryStore()
        self.retrieve = lru_cache(maxsize=128)(retriever) if cache else retriever
        self.generate = generator
        self.agent = agent

    def chat(self, request, trace=None):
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
            chunks = self.retrieve(redact_text(request.message))
            context = dict(message=redact_text(request.message), history=history,
                           chunks=[c.model_dump() for c in chunks])
            try:
                complexity, reasons = self.routing.classify(context)
                trace.update(complexity=complexity, reasons=reasons)
                generation = self.generate(build_prefix(), context, complexity)
            except ValueError:
                generation = None
            if generation:
                trace["usage"] = generation
                response = review_policy(generation.text, chunks)
        elif intent.route == RouteType.ORDER_RETURN and self.agent:
            name, result, checkpoint = self.agent(request, intent, history)
            trace["tool"] = name
            needs_approval = name in {"process_refund", "create_return"}
            mismatched = checkpoint and (checkpoint.session_id != request.session_id or checkpoint.tool_name != name)
            unapproved = needs_approval and not result.requires_hitl and result.ok and (
                not checkpoint or checkpoint.status != "approved")
            if mismatched or unapproved:
                response = handoff()
            else:
                response = review_tool(result, checkpoint)
        self.memory.add_message(*session, "user", redact_text(request.message))
        self.memory.add_message(*session, "assistant", redact_text(response.reply))
        return response
