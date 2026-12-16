import unittest
from datetime import datetime, timedelta, timezone
from threading import Event
from unittest.mock import Mock

from src.llm_eval.keep_warm import KeepWarm, scheduler
from src.llm_eval.llm_core import Generation, LLMCore, RoutingPolicy


class Member4Tests(unittest.TestCase):
    def test_routing_can_be_tuned(self):
        context = dict(message="chính sách", history=[])
        self.assertEqual(RoutingPolicy().classify(context), ("low", []))
        self.assertEqual(RoutingPolicy(long_request=4).classify(context), ("high", ["long_request"]))

    def test_schedule_shutdown_and_activity_windows(self):
        started, ended = Event(), Event()
        def run(stop, interval):
            started.set()
            if stop.wait(2):
                ended.set()
        warmer = Mock(enabled=True, run=run)
        with scheduler(warmer, 1):
            self.assertTrue(started.wait(1))
        self.assertTrue(ended.is_set())
        now = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
        ping = Mock(return_value=0)
        warmer = KeepWarm(ping, enabled=True, last_activity=now)
        self.assertFalse(warmer.tick(now + timedelta(hours=1)))
        warmer.last_activity = now.replace(hour=20)
        self.assertFalse(warmer.tick(warmer.last_activity))
        ping.assert_not_called()

    def test_budget_rejects_mandatory_input(self):
        backend = Mock()
        with self.assertRaises(ValueError):
            LLMCore(backend, budget=48).generate("x" * 48, {"message":"hello"}, "low")
        backend.assert_not_called()

    def test_provider_sees_fixed_prefix_and_bounded_context(self):
        provider = Mock(return_value=Generation("ok", "large"))
        core = LLMCore(provider, budget=100)
        core.generate("prefix", {"message": "hello", "history": ["x"*150]}, "high")
        args = provider.call_args.kwargs
        self.assertEqual(args["prefix"], "prefix")
        self.assertNotIn("xxxx", args["context"])
        self.assertIn("hello", args["context"])

    def test_warm_cost_pauses_pings(self):
        now = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
        ping = Mock(return_value=1)
        warm = KeepWarm(ping, last_activity=now)
        self.assertFalse(warm.tick(now))
        warm.enabled = True
        self.assertTrue(warm.tick(now))
        self.assertFalse(warm.tick(now))
        ping.assert_called_once()
