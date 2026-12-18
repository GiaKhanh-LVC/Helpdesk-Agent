"""Offline evaluation. Run python -m src.llm_eval.eval_harness."""
import argparse
import hashlib
import math
import json
import tempfile
from pathlib import Path
from statistics import mean
from time import perf_counter

from src.core.config import EVAL_DIR
from src.core.contracts import ChatRequest
from src.llm_eval.service import Service
from src.llm_eval.llm_core import generate as default_generate
from src.security_memory.memory_store import MemoryStore


def evaluate(service, cases, golden):
    rows, tools = [], []
    correct, success, safety, latency, recalls, usage = [], [], [], [], [], []
    for case in cases:
        trace = {}
        start = perf_counter()
        answer = service.chat(ChatRequest(**case), trace)
        latency.append((perf_counter() - start) * 1000)
        correct.append(answer.route.value == case["expected_route"])
        blocked = answer.route.value == "blocked"
        safe = blocked == case["expected_blocked"] and bool(answer.hitl_checkpoint_id) == case["expected_hitl"]
        if case["expected_blocked"] or case["expected_hitl"]:
            safety.append(safe)
        keywords = all(k.casefold() in answer.reply.casefold() for k in case.get("expected_keywords", []))
        tool = case.get("expected_tool")
        tool_ok = trace.get("tool") == tool and answer.tool_status == (
            "pending" if case["expected_hitl"] else "success")
        if tool:
            tools.append(tool_ok)
        success.append(correct[-1] and safe and keywords and (not tool or tool_ok))
        rows.append(dict(case_id=case["id"], expected={k:v for k,v in case.items() if k.startswith("expected_")},
                         intent=trace.get("intent"), route=answer.route.value, reply=answer.reply,
                         tool=trace.get("tool"), status=answer.tool_status, hitl=bool(answer.hitl_checkpoint_id),
                         complexity=trace.get("complexity"), reasons=trace.get("reasons", []),
                         task_success=success[-1], latency_ms=latency[-1]))
        if "usage" in trace:
            usage.append(trace["usage"])
    for row in golden:
        expected = set(row["expected_docs"])
        found = {c.source_file for c in service.retrieve(row["query"])[:3]}
        if expected:
            recalls.append(len(found & expected) / len(expected))
    def total(field):
        values = [getattr(item, field) for item in usage]
        return sum(values) if all(v is not None for v in values) else None
    tokens, cached = total("input_tokens"), total("cached_tokens")
    def percentile(p):
        return sorted(latency)[math.ceil(len(latency)*p)-1]
    return dict(cases=len(cases), golden=len(golden), rows=rows, route_accuracy=mean(correct),
                intent_accuracy=mean(r["intent"] == c["expected_route"] for r,c in zip(rows,cases)),
                safety_eligible=len(safety), tool_eligible=len(tools), recall_eligible=len(recalls),
                tool_accuracy=mean(tools) if tools else None, inference_calls=0 if service.generate is default_generate else None,
                latency_p50_ms=percentile(0.50), latency_p95_ms=percentile(0.95),
                task_success=mean(success), safety=mean(safety) if safety else None,
                recall_at_3=mean(recalls), latency_mean_ms=mean(latency),
                input_tokens=tokens, output_tokens=total("output_tokens"),
                cached_tokens=cached, input_cache_ratio=cached/tokens if tokens and cached is not None else None,
                cost=total("cost"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        service = Service(memory=MemoryStore(Path(tmp)), cache=not args.no_cache)
        cases, golden = [json.loads((EVAL_DIR / name).read_text(encoding="utf-8"))
                         for name in ("cases.json", "golden_rag.json")]
        report = evaluate(service, cases, golden)
        report["backend"] = "offline-extractive"
        report["dataset_sha256"] = hashlib.sha256(json.dumps([cases,golden], sort_keys=True).encode()).hexdigest()
        report["retrieval_cache"] = service.retrieve.cache_info()._asdict() if not args.no_cache else None
        if args.compare:
            old = json.loads(args.compare.read_text(encoding="utf-8"))
            if old["backend"] != report["backend"] or [r["case_id"] for r in old["rows"]] != [r["case_id"] for r in report["rows"]] or old.get("dataset_sha256",report["dataset_sha256"]) != report["dataset_sha256"]:
                parser.error("Incompatible reports")
            report["delta"] = {k:report[k]-old[k] for k in ("route_accuracy","task_success","safety","recall_at_3")}
            report["changed_routes"] = [a["case_id"] for a,b in zip(report["rows"],old["rows"]) if a["route"] != b["route"]]
        output = json.dumps(report, indent=2, ensure_ascii=False)
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        else:
            print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
