"""Provider-neutral prompt construction. The offline backend only extracts evidence."""
import json
import re
from dataclasses import dataclass
from functools import lru_cache

from src.core.config import LARGE_MODEL, SMALL_MODEL, POLICIES_DIR, PROMPTS_DIR, TOKEN_BUDGET_CONTEXT


@lru_cache(maxsize=16)
def build_prefix(tool_schemas="[]", policy_summaries=None):
    parts = [(PROMPTS_DIR / name).read_text(encoding="utf-8")
             for name in ("system_prompt.md", "SKILL.md")]
    if policy_summaries is None:
        policy_summaries = "\n".join(
            path.read_text(encoding="utf-8").splitlines()[0]
            for path in sorted(POLICIES_DIR.glob("*.md")))
    return "\n\n".join([*parts, tool_schemas, policy_summaries])


@dataclass(frozen=True)
class Generation:
    text: str
    model: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    cost: float | None = None


@dataclass(frozen=True)
class RoutingPolicy:
    long_request: int = 240
    history_turns: int = 6

    def classify(self, context):
        message = context["message"].casefold()
        reasons = []
        if len(message) >= self.long_request:
            reasons.append("long_request")
        if len(context["history"]) >= self.history_turns:
            reasons.append("long_history")
        if re.search(r"\b(?:và|đồng thời|so sánh|ngoại lệ)\b", message):
            reasons.append("compound_request")
        return ("high" if reasons else "low"), reasons


def count_tokens(text):
    # Dependency-free strict upper bound for byte-level BPE.
    return len(text.encode("utf-8"))


class LLMCore:
    def __init__(self, provider=None, budget=TOKEN_BUDGET_CONTEXT, counter=count_tokens,
                 reply_reserve=None):
        self.provider = provider
        self.budget = budget
        self.counter = counter  # Inject the selected model's tokenizer for tighter packing.
        self.reserve = min(256, budget // 8) if reply_reserve is None else reply_reserve
        if not 0 <= self.reserve < budget:
            raise ValueError("Invalid reply reserve")

    def select_tool(self, message, history, candidate):
        """The offline planner accepts a grounded action. Providers may decline it."""
        if self.provider is None:
            return candidate
        context = dict(message=message, history=history, candidate=candidate)
        complexity, _ = RoutingPolicy().classify(context)
        try:
            decision = self.generate('Return JSON {"tool": <candidate or null>}.', context, complexity)
            value = json.loads(decision.text)
        except (ValueError, TypeError):
            return None
        return candidate if isinstance(value, dict) and value.get("tool") == candidate else None

    def generate(self, prefix, dynamic_context, complexity):
        model = LARGE_MODEL if complexity in ("high", "complex", "large") else SMALL_MODEL
        context = dict(dynamic_context)
        context["history"] = list(context.get("history", []))
        context["chunks"] = list(context.get("chunks", []))
        while True:
            body = json.dumps(context, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            if self.counter(prefix) + self.counter(body) + 12 + self.reserve <= self.budget:
                break
            if context["history"]:
                context["history"].pop(0)
            elif context["chunks"]:
                context["chunks"].pop()
            else:
                raise ValueError("Input exceeds context budget")
        if self.provider:
            return self.provider(model=model, prefix=prefix, context=body)
        chunks = context["chunks"]
        reply = "\n".join(f'{ch["content"]} [{ch["doc_id"]}]' for ch in chunks[:2])
        return Generation(reply, model, cost=0.0)


class ChatCompletionsProvider:
    """Inject a configured SDK client. Only an explicit generate call sends input."""
    def __init__(self, client):
        self.client = client

    def __call__(self, *, model, prefix, context):
        response = self.client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": prefix},
                      {"role": "user", "content": context}])
        usage = response.usage
        details = getattr(usage, "prompt_tokens_details", None)
        return Generation(response.choices[0].message.content or "", model,
                          getattr(usage, "prompt_tokens", None),
                          getattr(usage, "completion_tokens", None),
                          getattr(details, "cached_tokens", None))


generate = LLMCore().generate
