"""Provider-neutral prompt construction. The offline backend only extracts evidence."""
import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache

from src.core.config import LARGE_MODEL, SMALL_MODEL, POLICIES_DIR, PROMPTS_DIR, TOKEN_BUDGET_CONTEXT


def build_prefix(tool_schemas="[]", policy_summaries=None, *, policies_dir=POLICIES_DIR,
                 policy_version=""):
    if policy_summaries is None:
        headings = []
        for path in sorted(policies_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".md", ".txt"}:
                lines = path.read_text(encoding="utf-8").strip().splitlines()
                if lines:
                    headings.append(lines[0])
        policy_summaries = "\n".join(headings)
    return _render_prefix(tool_schemas, policy_summaries, policy_version)


@lru_cache(maxsize=16)
def _render_prefix(tool_schemas, policy_summaries, policy_version):
    parts = [(PROMPTS_DIR / name).read_text(encoding="utf-8")
             for name in ("system_prompt.md", "SKILL.md")]
    return "\n\n".join([*parts, tool_schemas, policy_summaries, policy_version])


class ProviderUnavailable(RuntimeError):
    """Provider failed; upstream details must stay out of customer replies."""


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
                 reply_reserve=None, small_model=SMALL_MODEL, large_model=LARGE_MODEL):
        self.provider = provider
        self.budget = budget
        self.counter = counter  # Inject the selected model's tokenizer for tighter packing.
        self.small_model, self.large_model = small_model, large_model
        self.reserve = min(256, budget // 8) if reply_reserve is None else reply_reserve
        if not 0 <= self.reserve < budget:
            raise ValueError("Invalid reply reserve")
        if isinstance(provider, ChatCompletionsProvider) and not self.reserve:
            raise ValueError("Chat Completions requires a positive output reserve")

    def select_tool(self, message, history, candidate):
        """The offline planner accepts a grounded action. Providers may decline it."""
        if self.provider is None:
            return candidate
        context = dict(message=message, history=history, candidate=candidate)
        complexity, _ = RoutingPolicy().classify(context)
        try:
            decision = self.generate('Return JSON {"tool": <candidate or null>}.', context, complexity)
            value = json.loads(decision.text)
        except (ValueError, TypeError, ProviderUnavailable):
            return None
        return candidate if isinstance(value, dict) and value.get("tool") == candidate else None

    def generate(self, prefix, dynamic_context, complexity):
        model = self.large_model if complexity in ("high", "complex", "large") else self.small_model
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
            try:
                arguments = dict(model=model, prefix=prefix, context=body)
                if isinstance(self.provider, ChatCompletionsProvider):
                    arguments["output_limit"] = self.reserve
                return self.provider(**arguments)
            except Exception as exc:
                raise ProviderUnavailable("Model provider unavailable") from exc
        chunks = context["chunks"]
        reply = "\n".join(f'{ch["content"]} [{ch["doc_id"]}]' for ch in chunks[:2])
        return Generation(reply, model, cost=0.0)


class ChatCompletionsProvider:
    """Inject a configured SDK client. Only an explicit generate call sends input."""
    def __init__(self, client, *, output_parameter="max_completion_tokens", timeout=15):
        if output_parameter not in {"max_completion_tokens", "max_tokens"}:
            raise ValueError("Unsupported output token parameter")
        if timeout <= 0:
            raise ValueError("Provider timeout must be positive")
        self.client = client
        self.output_parameter = output_parameter
        self.timeout = timeout

    def __call__(self, *, model, prefix, context, output_limit=256):
        response = self.client.chat.completions.create(
            model=model,
            timeout=self.timeout,
            **{self.output_parameter: output_limit},
            messages=[{"role": "system", "content": prefix},
                      {"role": "user", "content": context}])
        usage = response.usage
        details = getattr(usage, "prompt_tokens_details", None)
        return Generation(response.choices[0].message.content or "", model,
                          getattr(usage, "prompt_tokens", None),
                          getattr(usage, "completion_tokens", None),
                          getattr(details, "cached_tokens", None))


def configured_core():
    mode = os.getenv("HELPDESK_LLM_PROVIDER", "offline").lower()
    if mode == "offline":
        return LLMCore()
    if mode not in {"openai", "openai-compatible"}:
        raise ValueError("Unknown HELPDESK_LLM_PROVIDER")
    key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("HELPDESK_LLM_BASE_URL") if mode == "openai-compatible" else None
    if not key or (mode == "openai-compatible" and not base_url):
        raise ValueError("Provider requires an API key and compatible mode requires a base URL")
    from openai import OpenAI
    timeout = float(os.getenv("HELPDESK_LLM_TIMEOUT", "15"))
    client = OpenAI(api_key=key, base_url=base_url, max_retries=0, timeout=timeout)
    adapter = ChatCompletionsProvider(client, timeout=timeout, output_parameter=os.getenv(
        "HELPDESK_LLM_OUTPUT_PARAMETER", "max_completion_tokens" if mode == "openai" else "max_tokens"))
    return LLMCore(adapter, reply_reserve=int(os.getenv("HELPDESK_LLM_OUTPUT_TOKENS", "256")),
                   small_model=os.getenv("SMALL_MODEL", SMALL_MODEL),
                   large_model=os.getenv("LARGE_MODEL", LARGE_MODEL))


generate = LLMCore().generate
