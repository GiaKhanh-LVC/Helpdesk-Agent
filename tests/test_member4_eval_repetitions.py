import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.llm_eval import eval_harness as harness


class EvaluationRepetitionsTests(unittest.TestCase):
    def test_aggregate_keeps_missing_measurements_distinct_from_zero(self):
        metrics = harness.aggregate_runs([
            {"route_accuracy": 0.25, "recall_at_3": None, "inference_calls": 0},
            {"route_accuracy": 0.75, "recall_at_3": None, "inference_calls": 0},
        ])
        self.assertEqual(metrics["route_accuracy"], {"mean": 0.5, "std": 0.25, "n": 2})
        self.assertEqual(metrics["recall_at_3"], {"mean": None, "std": None, "n": 0})
        self.assertEqual(metrics["inference_calls"], {"mean": 0, "std": 0, "n": 2})
        single = harness.aggregate_runs([{"recall_at_3": 0.75}])
        self.assertEqual(single["recall_at_3"], {"mean": 0.75, "std": 0, "n": 1})

    def test_each_repetition_starts_with_fresh_memory_and_cache(self):
        directories = []
        backends = []

        class TestService:
            def __init__(self, data_dir, cache):
                self.data = data_dir
                self.backend = FakeBackend(cache)
                directories.append(data_dir)
                backends.append(self.backend)

        class FakeBackend:
            def __init__(self, cache):
                self.enabled = cache
                self.closed = False

            def close(self):
                self.closed = True

        def check_run(service, cases, golden):
            self.assertTrue(service.backend.enabled)
            self.assertFalse((service.data / "memory").exists())
            self.assertFalse((service.data / "index").exists())
            self.assertEqual((service.data / "ledger.json").read_bytes(), b"[]")
            (service.data / "memory").mkdir()
            (service.data / "index").mkdir()
            (service.data / "ledger.json").write_bytes(b"modified")
            return {}

        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            (source / "policies").mkdir()
            for name in ("orders.json", "inventory.json", "ledger.json", "tickets.json"):
                (source / name).write_bytes(b"[]")
            with patch.multiple(harness, DATA_DIR=source, Service=TestService, evaluate=check_run):
                for _ in range(3):
                    harness.evaluate_run(([], [], True))
            self.assertEqual((source / "ledger.json").read_bytes(), b"[]")
        self.assertEqual(len(set(directories)), 3)
        self.assertTrue(all(not path.exists() for path in directories))
        self.assertTrue(all(backend.closed for backend in backends))

    def test_k_requires_a_positive_integer(self):
        self.assertEqual(harness.positive_int("3"), 3)
        for value in ("0", "-1", "2.5", "abc"):
            with self.subTest(value=value), self.assertRaises(argparse.ArgumentTypeError):
                harness.positive_int(value)
