"""Offline evaluation. Run python -m src.llm_eval.eval_harness."""
import argparse
import hashlib
import math
import json
import multiprocessing
import sys
import tempfile
import shutil
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, pstdev
from time import perf_counter

from src.core.config import DATA_DIR, EVAL_DIR, LOGS_DIR, RAG_TOP_K_HYBRID, RAG_TOP_K_RERANK
from src.core.contracts import ChatRequest
from src.llm_eval.service import Service
from src.llm_eval.integration import RagUnavailable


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
                         policy_error=trace.get("policy_error"), cache=trace.get("cache"),
                         task_success=success[-1], latency_ms=latency[-1]))
        if "usage" in trace:
            usage.append(trace["usage"])
    recall_rows = []
    for row in golden:
        expected = set(row["expected_docs"])
        try:
            found = {c.source_file for c in service.retrieve(row["query"])[:3]}
        except RagUnavailable as exc:
            recall_rows.append(dict(id=row["id"], error=str(exc)))
            continue
        recall_rows.append(dict(id=row["id"], files=sorted(found), expected=sorted(expected)))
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
                safety_eligible=len(safety), tool_eligible=len(tools), recall_eligible=len(golden),
                recall_rows=recall_rows, recall_measured=len(recalls),
                tool_accuracy=mean(tools) if tools else None, inference_calls=0 if not service.core.provider else None,
                latency_p50_ms=percentile(0.50), latency_p95_ms=percentile(0.95),
                task_success=mean(success), safety=mean(safety) if safety else None,
                recall_at_3=mean(recalls) if recalls and len(recalls)==len(golden) else None, latency_mean_ms=mean(latency),
                input_tokens=tokens, output_tokens=total("output_tokens"),
                cached_tokens=cached, input_cache_ratio=cached/tokens if tokens and cached is not None else None,
                cost=total("cost"))


SCORES = ("route_accuracy", "task_success", "safety", "recall_at_3", "tool_accuracy")
METRICS = (*SCORES, "intent_accuracy", "recall_measured", "latency_mean_ms", "latency_p50_ms",
           "latency_p95_ms", "inference_calls", "input_tokens", "output_tokens", "cached_tokens",
           "input_cache_ratio", "cost")


def evaluate_run(job):
    cases, golden, cache = job
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp)
        for name in ("orders.json", "inventory.json", "ledger.json", "tickets.json"):
            shutil.copyfile(DATA_DIR / name, data / name)
        shutil.copytree(DATA_DIR / "policies", data / "policies")
        service = Service(data_dir=data, cache=cache)
        try:
            report = evaluate(service, cases, golden)
        finally:
            service.backend.close()
    return report


def aggregate_runs(reports):
    metrics = {}
    for name in METRICS:
        values = [report[name] for report in reports if report.get(name) is not None]
        metrics[name] = dict(mean=mean(values) if values else None,
                             std=pstdev(values) if values else None, n=len(values))
    return metrics


def positive_int(value):
    try:
        count = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("k must be a positive integer") from None
    if count < 1:
        raise argparse.ArgumentTypeError("k must be a positive integer")
    return count


def write_json(path, report):
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def score_delta(report, baseline):
    return {key: report[key] - baseline[key]
            if report.get(key) is not None and baseline.get(key) is not None else None
            for key in SCORES}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=positive_int, default=3, help="Independent repetitions (default: 3)")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--output", type=Path, help="Also write the aggregate report to this path")
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()

    cases, golden = [json.loads((EVAL_DIR / name).read_text(encoding="utf-8"))
                     for name in ("cases.json", "golden_rag.json")]
    case_ids = [case["id"] for case in cases]
    metadata = dict(backend="offline-extractive",
                    dataset_sha256=hashlib.sha256(json.dumps([cases, golden], sort_keys=True).encode()).hexdigest(),
                    output_cache_enabled=not args.no_cache,
                    rag_top_k_hybrid=RAG_TOP_K_HYBRID, rag_top_k_rerank=RAG_TOP_K_RERANK)
    baseline = None
    if args.compare:
        baseline = json.loads(args.compare.read_text(encoding="utf-8"))
        previous_ids = baseline.get("case_ids", [row["case_id"] for row in baseline.get("rows", [])])
        if (baseline.get("backend") != metadata["backend"] or previous_ids != case_ids
                or baseline.get("dataset_sha256", metadata["dataset_sha256"]) != metadata["dataset_sha256"]):
            parser.error("Incompatible reports")

    runs_dir = LOGS_DIR / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    directory = Path(tempfile.mkdtemp(prefix=f"{stamp}-", dir=runs_dir))
    reports = []
    files = []
    job = cases, golden, not args.no_cache
    # One fresh process per repetition also resets module-level caches.
    with multiprocessing.get_context("spawn").Pool(processes=1, maxtasksperchild=1) as pool:
        for number, report in enumerate(pool.imap(evaluate_run, [job] * args.k), 1):
            report.update(metadata, run=number)
            if baseline:
                report["delta"] = score_delta(report, baseline)
                if "rows" in baseline:
                    report["changed_routes"] = [actual["case_id"]
                                                for actual, old in zip(report["rows"], baseline["rows"])
                                                if actual["route"] != old["route"]]
            filename = f"run-{number:03d}.json"
            write_json(directory / filename, report)
            reports.append(report)
            files.append(filename)

    metrics = aggregate_runs(reports)
    # Keep single-run rows and flat scalar fields for existing consumers.
    summary = dict(reports[0]) if args.k == 1 else {}
    summary.update(metadata, k=args.k, cases=len(cases), golden=len(golden), case_ids=case_ids,
                   metrics=metrics, std_definition="population", run_files=files)
    for field in ("safety_eligible", "tool_eligible", "recall_eligible"):
        summary[field] = reports[0][field]
    summary.update({name: stat["mean"] for name, stat in metrics.items()})
    if baseline:
        summary["delta"] = score_delta(summary, baseline)
    write_json(directory / "aggregate.json", summary)
    if args.output:
        write_json(args.output, summary)
    else:
        print(json.dumps(summary, indent=2))
    for report in reports:
        print(f'Run {report["run"]}: ' + ", ".join(
            f'{name}={report[name]}' for name in (*SCORES, "latency_mean_ms")), file=sys.stderr)
    print("Mean ± Std (population):", file=sys.stderr)
    for name, stat in metrics.items():
        line = (f'{stat["mean"]:.6g} ± {stat["std"]:.6g}' if stat["n"] else "N/A")
        print(f'  {name}: {line} (n={stat["n"]}/{args.k})', file=sys.stderr)
    print(f"Saved: {directory / 'aggregate.json'}", file=sys.stderr)


if __name__ == "__main__":
    main()
