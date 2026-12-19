import hashlib
import os
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.core.contracts import ChatRequest, RetrievedChunk, UserFact
from src.llm_eval.integration import PolicyBackend, RagUnavailable
from src.llm_eval.llm_core import ChatCompletionsProvider, Generation, LLMCore, build_prefix, configured_core
from src.llm_eval.service import Service


def evidence(version="v1"):
    return RetrievedChunk(doc_id="doc#1", source_file="policy.md", policy_version=version,
                          score=1, content="Bảo hành 12 tháng.")


class Member4Regressions(unittest.TestCase):
    def test_facts_skip_both_cache_operations_on_new_session(self):
        with tempfile.TemporaryDirectory() as folder:
            service = Service(data_dir=folder, retriever=lambda _: [evidence()])
            cache = service.backend.cache = Mock()
            service.memory.add_fact("s", "u", UserFact(fact="record exists", source="user", date="2026-12-19"))
            answer = service.chat(ChatRequest(session_id="s", user_id="u", message="Bảo hành bao lâu?"))
            self.assertEqual(answer.route, "policy")
            cache.get.assert_not_called()
            cache.set.assert_not_called()

    def test_index_cache_and_prefix_refresh_on_content_only_edit(self):
        import src.rag_cache as rag

        def documents(root):
            return [dict(content=path.read_text(encoding="utf-8"),
                         metadata={"source": path.name, "title": "Same title"})
                    for path in Path(root).glob("*.md")]

        def fingerprint(docs):
            return hashlib.sha256(docs[0]["content"].encode()).hexdigest()

        def ingest(source, folder):
            (folder / "version").write_text(fingerprint(documents(source)), encoding="utf-8")

        def retriever(folder):
            version = (folder / "version").read_text(encoding="utf-8")
            return SimpleNamespace(policy_version=version, embedding_model_name="stub",
                                   retrieve=lambda _: [evidence(version)])

        fake_ingest = SimpleNamespace(load_documents=documents, compute_policy_version=fingerprint)
        with tempfile.TemporaryDirectory() as folder:
            policy = Path(folder) / "policies" / "policy.md"
            policy.parent.mkdir()
            policy.write_text("# Same title\nFirst", encoding="utf-8")
            backend = PolicyBackend(folder)
            # Install optional attributes without invoking the lazy imports.
            with patch.dict(rag.__dict__, dict(PolicyRetriever=retriever, ingest_policies=ingest,
                                               PolicyOutputCache=Mock(side_effect=lambda *a, **k: Mock()))), \
                    patch.dict(sys.modules, {"src.rag_cache.ingest": fake_ingest}):
                try:
                    old = backend.retrieve("warranty")[0].policy_version
                    old_cache = backend.cache
                    self.assertEqual(backend.retrieve("warranty")[0].policy_version, old)
                    self.assertIs(backend.cache, old_cache)
                    policy.write_text("# Same title\nSecond", encoding="utf-8")
                    new = backend.retrieve("warranty")[0].policy_version
                    self.assertNotEqual(old, new)
                    self.assertIsNot(backend.cache, old_cache)
                    old_cache.close.assert_called_once()
                    self.assertNotEqual(build_prefix(policy_summaries="Same title", policy_version=old),
                                        build_prefix(policy_summaries="Same title", policy_version=new))
                    policy.unlink()
                    with patch.object(fake_ingest, "compute_policy_version", side_effect=ValueError):
                        with self.assertRaises(RagUnavailable):
                            backend.retrieve("warranty")
                finally:
                    backend.close()

    def test_provider_enforces_cap_and_fails_closed(self):
        sdk = Mock()
        create = sdk.chat.completions.create
        create.return_value = SimpleNamespace(usage=None, choices=[
            SimpleNamespace(message=SimpleNamespace(content="Bảo hành 12 tháng. [doc#1]"))])
        core = LLMCore(ChatCompletionsProvider(sdk, timeout=2), reply_reserve=200)
        with tempfile.TemporaryDirectory() as folder:
            service = Service(data_dir=folder, core=core, retriever=lambda _: [evidence()])
            request = ChatRequest(session_id="s", user_id="u", message="Chính sách bảo hành bao lâu?")
            # This test isolates the provider in the policy stage, regardless of router version.
            service.router_accepts_llm = False
            self.assertEqual(service.chat(request).route, "policy")
            self.assertEqual(create.call_args.kwargs["max_completion_tokens"], 200)
            self.assertEqual(create.call_args.kwargs["timeout"], 2)
            for error in (TimeoutError("hidden"), RuntimeError("hidden")):
                create.side_effect = error
                trace = {}
                answer = service.chat(request, trace)
                self.assertEqual(answer.route, "handoff")
                self.assertEqual(trace["policy_error"], "provider_unavailable")

    def test_response_from_replaced_generation_is_not_cached_or_delivered(self):
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(1) as pool:
            in_model, resume = Event(), Event()

            def generate(*args):
                in_model.set()
                if not resume.wait(5):
                    raise TimeoutError("test gate")
                return Generation("Bảo hành 12 tháng. [doc#1]", "stub")

            service = Service(data_dir=folder, retriever=lambda _: [evidence()], generator=generate)
            service.backend.index = object()
            old_cache = service.backend.cache = Mock()
            old_cache.get.return_value = None
            future = pool.submit(service.policy, "Bảo hành bao lâu?", [], {})
            try:
                self.assertTrue(in_model.wait(2))
                with service.backend.lock:
                    service.backend.index = object()
                    new_cache = service.backend.cache = Mock()
            finally:
                resume.set()
            self.assertEqual(future.result(timeout=2).route, "handoff")
            old_cache.set.assert_not_called()
            new_cache.set.assert_not_called()

    def test_configured_compatible_provider_is_explicit(self):
        sdk = Mock()
        sdk.return_value.chat.completions.create.return_value = SimpleNamespace(usage=None, choices=[
            SimpleNamespace(message=SimpleNamespace(content="stub"))])
        env = dict(HELPDESK_LLM_PROVIDER="openai-compatible", LLM_API_KEY="fixture",
                   HELPDESK_LLM_BASE_URL="http://localhost:1/v1", HELPDESK_LLM_OUTPUT_TOKENS="90",
                   SMALL_MODEL="small-fixture")
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(configured_core().provider)
        with patch.dict(os.environ, env, clear=True), patch.dict(sys.modules, {"openai": SimpleNamespace(OpenAI=sdk)}):
            core = configured_core()
            sdk.return_value.chat.completions.create.assert_not_called()
            core.generate("system", {"message": "hello"}, "low")
            args = sdk.return_value.chat.completions.create.call_args.kwargs
            self.assertEqual((args["model"], args["max_tokens"]), ("small-fixture", 90))
            self.assertEqual(sdk.call_args.kwargs["max_retries"], 0)

    def test_parallel_users_and_same_user_serialization(self):
        with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(3) as pool:
            service = Service(data_dir=folder)
            entered, release, other, same = Event(), Event(), Event(), Event()
            first = "one"
            distinct = next(str(i) for i in range(100) if hash(str(i)) % 64 != hash(first) % 64)

            def controlled(request, trace):
                if request.session_id == "first":
                    entered.set()
                    if not release.wait(5):
                        raise TimeoutError("test gate")
                elif request.user_id == first:
                    same.set()
                else:
                    other.set()

            def request(session, user):
                return ChatRequest(session_id=session, user_id=user, message="hello")

            with patch.object(service, "_chat", side_effect=controlled):
                a = pool.submit(service.chat, request("first", first))
                try:
                    self.assertTrue(entered.wait(2))
                    b = pool.submit(service.chat, request("second", first))
                    c = pool.submit(service.chat, request("other", distinct))
                    self.assertTrue(other.wait(2))
                    self.assertFalse(same.is_set())
                finally:
                    release.set()
                for item in (a, b, c):
                    item.result(timeout=3)
                self.assertTrue(same.is_set())
