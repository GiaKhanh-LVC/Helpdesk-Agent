import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

from src.agent_tools.hitl_checkpoint import resolve_checkpoint
from src.app import create_app
from src.core.contracts import RetrievedChunk
from src.llm_eval.llm_core import Generation, LLMCore
from src.llm_eval.service import Service
from src.rag_cache.output_cache import PolicyOutputCache


class IntegrationTests(unittest.TestCase):
    def test_order_and_checkpoint_over_http(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "orders.json").write_text(json.dumps([dict(order_id="ORD-4000", total=300000,
                                                              status="shipping")]), encoding="utf-8")
            session = dict(session_id="session", user_id="user")
            checkpoints = data / "memory/hitl_checkpoints.json"
            ledger = data / "ledger.json"
            with TestClient(create_app(Service(data_dir=data))) as client:
                def chat(message):
                    response = client.post("/chat", json=dict(message=message, **session))
                    self.assertEqual(response.status_code, 200)
                    return response.json()
                self.assertEqual(client.post("/chat", json={}).status_code, 422)
                self.assertEqual(chat("Kiểm tra đơn hàng ORD-4000")["tool_status"], "success")
                for decision in ("rejected", "approved"):
                    answer = chat("Đơn ORD-4000 lỗi, tôi muốn hoàn tiền 50%.")
                    self.assertEqual(answer["tool_status"], "pending")
                    self.assertFalse(ledger.exists())
                    checkpoint = answer["hitl_checkpoint_id"]
                    result = resolve_checkpoint(checkpoint, decision, checkpoints, ledger)
                    self.assertTrue(result["ok"])
                    self.assertFalse(resolve_checkpoint(checkpoint, decision, checkpoints, ledger)["ok"])
                self.assertEqual([entry["amount"] for entry in json.loads(ledger.read_bytes())], [150000])

    def test_http_policy_cache_rechecks_evidence(self):
        chunk = RetrievedChunk(doc_id="doc#1", content="[doc#1] # Chính sách\n- Bảo hành 12 tháng.",
                               source_file="policy.md", policy_version="v1", score=1)
        with tempfile.TemporaryDirectory() as tmp:
            svc = Service(data_dir=tmp, retriever=lambda _: [chunk])
            cache = svc.backend.cache = PolicyOutputCache(Path(tmp) / "cache.db")
            # Isolate the embedding dependency. Citation checking and SQLite are real.
            with patch.object(cache, "_encode_query", return_value=np.array([1], dtype=np.float32)), TestClient(create_app(svc)) as client:
                def chat(session):
                    return client.post("/chat", json=dict(session_id=session, user_id=session,
                                                          message="Bảo hành bao lâu?")).json()
                first = chat("one")
                self.assertEqual(first["citations"], ["doc#1"])
                self.assertFalse(first["cache_hit"])
                self.assertTrue(chat("two")["cache_hit"])
                cache.set("Bảo hành bao lâu?", "v1", "policy", "Miễn phí mãi mãi [doc#1].", ["doc#1"])
                self.assertFalse(chat("three")["cache_hit"])

    def test_model_cannot_substitute_another_tool(self):
        core = LLMCore(provider=lambda **_: Generation('{"tool":"process_refund"}', "model"))
        self.assertIsNone(core.select_tool("Tra cứu đơn hàng", [], "get_order_status"))
