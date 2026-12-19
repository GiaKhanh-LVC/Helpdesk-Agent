"""Adapters for the local policy index and the checkpoint-gated agent."""
import json
import re
import sqlite3
import tempfile
from functools import partial
from pathlib import Path
from threading import RLock

from src.agent_tools.agent_loop import run_agent_loop
from src.agent_tools.local_tools import TOOL_REGISTRY, get_order_status
from src.core.config import AUDIT_LOG_FILE, DATA_DIR
from src.core.contracts import HITLRequest, ToolResult
from src.security_memory.redactor import redact_text


class RagUnavailable(RuntimeError):
    pass


class PolicyBackend:
    def __init__(self, data_dir, cache=True):
        self.data = Path(data_dir)
        self.use_cache = cache
        self.index = None
        self.cache = None
        self.lock = RLock()
        self._staging = None
        self.prefix_summaries = ""

    def retrieve(self, query):
        with self.lock:
            try:
                from src.rag_cache import PolicyOutputCache, PolicyRetriever, ingest_policies
                from src.rag_cache.ingest import compute_policy_version, load_documents
                policies = self.data / "policies"
                documents = load_documents(policies)
                version = compute_policy_version(documents)
                if self.index is None or self.index.policy_version != version:
                    with tempfile.TemporaryDirectory() as staging:
                        source = Path(staging) / "policies"
                        for doc in documents:
                            target = source / doc["metadata"]["source"]
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_text(doc["content"], encoding="utf-8")
                        self._replace_index(source, version, ingest_policies, PolicyRetriever, PolicyOutputCache)
                        self.prefix_summaries = "\n".join(d["metadata"]["title"] for d in documents)
                return self.index.retrieve(query)
            except (ImportError, OSError, ValueError, RuntimeError, sqlite3.Error) as exc:
                raise RagUnavailable("Policy retrieval unavailable") from exc

    def _replace_index(self, source, version, ingest, retriever, cache_factory):
        staging = tempfile.TemporaryDirectory()
        candidate_cache = None
        try:
            folder = Path(staging.name)
            # Build from a captured copy, then publish only a complete generation.
            ingest(source, folder)
            index = retriever(folder)
            if index.policy_version != version:
                raise ValueError("Policy generation mismatch")
            if self.use_cache:
                candidate_cache = cache_factory(folder / "policy_cache.db",
                                                embedding_model_name=index.embedding_model_name)
        except Exception:
            if candidate_cache is not None:
                candidate_cache.close()
            staging.cleanup()
            raise
        self.close()
        self.index, self.cache, self._staging = index, candidate_cache, staging

    def close(self):
        with self.lock:
            if self.cache is not None:
                self.cache.close()
            self.index = self.cache = None
            self.prefix_summaries = ""
            if self._staging is not None:
                self._staging.cleanup()
                self._staging = None


def agent_adapter(data_dir, core, audit_log_path=None):
    data = Path(data_dir)
    checkpoints = data / "memory" / "hitl_checkpoints.json"
    tickets = data / "tickets.json"
    log_path = (
        Path(audit_log_path)
        if audit_log_path is not None
        else (AUDIT_LOG_FILE if data.resolve() == DATA_DIR.resolve() else data / "audit.jsonl")
    )
    registry = dict(TOOL_REGISTRY)
    for tool, params in {
        "get_order_status": {"orders_file": data / "orders.json"},
        "create_ticket": {"tickets_file": tickets},
        "check_inventory": {"inventory_file": data / "inventory.json"},
    }.items():
        registry[tool] = partial(registry[tool], **params)

    def agent(request, intent, history):
        message = redact_text(request.message)
        lower = message.casefold()
        order = re.search(r"\bORD-[\w-]+\b", message, re.I)
        product = re.search(r"\bSP\d+\b", message, re.I)
        order_id = order[0].upper() if order else intent.order_id
        name, args = None, {}
        if "hoàn tiền" in lower or "refund" in lower:
            # A percentage needs a recorded total. Never infer a monetary amount.
            percent = re.search(r"(?<![\d.,-])(\d{1,3})\s*%", lower)
            amount = re.search(r"(?<![\d.,-])(\d+(?:[.]\d{3})*)\s*(?:đồng|vnd|đ)\b", lower)
            total = None
            if order_id and percent and 0 < int(percent[1]) <= 100:
                row = get_order_status(order_id, orders_file=data / "orders.json")
                if row.ok:
                    total = row.data.get("total")
            value = (total * int(percent[1]) / 100 if isinstance(total, (int, float))
                     else int(amount[1].replace(".", "")) if amount and not percent else None)
            if order_id and value and value > 0:
                name, args = "process_refund", dict(order_id=order_id, amount=value, reason=message)
        elif order_id and "trả hàng" in lower:
            name, args = "create_return", dict(order_id=order_id, reason=message)
        elif "ticket" in lower and "tạo" in lower:
            name = "create_ticket"
            args = dict(subject="Yêu cầu hỗ trợ", description=message, order_id=order_id,
                        session_id=request.session_id, user_id=request.user_id)
        elif product or intent.product_id:
            name = "check_inventory"
            args = dict(product_id=product[0] if product else intent.product_id)
        elif order_id and ("đơn hàng" in lower or "tra cứu" in lower):
            name, args = "get_order_status", dict(order_id=order_id)

        def decide(messages):
            choice = core.select_tool(message, history, name) if len(messages) == 1 and name else None
            if choice:
                # Only adapter-owned fields enter the registry. Paths never come from model output.
                return dict(type="tool_call", tool_name=choice, args=args)
            return dict(type="final", reply="")

        result = run_agent_loop(intent, message, request.session_id, request.user_id, decide,
                                tickets_file=tickets, checkpoint_file=checkpoints,
                                tool_registry=registry, audit_log_path=log_path)
        if result["status"] == "waiting_hitl":
            record = json.loads(checkpoints.read_text(encoding="utf-8"))[result["hitl_checkpoint_id"]]
            checkpoint = HITLRequest.model_validate(record)
            return name, ToolResult(ok=False, requires_hitl=True), checkpoint
        if result["status"] == "completed" and result["tool_history"]:
            last = result["tool_history"][-1]
            outcome = ToolResult.model_validate(last["result"])
            if outcome.ok and isinstance(outcome.data, dict):
                public = {"get_order_status": ("order_id", "status"), "check_inventory": ("name", "stock"),
                          "create_ticket": ("ticket_id", "status")}[last["tool"]]
                outcome.data = {key: outcome.data[key] for key in public if key in outcome.data}
            return last["tool"], outcome, None
        return None, ToolResult(ok=False), None

    return agent
