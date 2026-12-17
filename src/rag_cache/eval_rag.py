from __future__ import annotations

import json
from pathlib import Path

from src.core.config import EVAL_DIR
from src.core.contracts import RouteType
from src.rag_cache.citation_checker import strip_or_fix_citations, verify_citations
from src.rag_cache.output_cache import PolicyOutputCache
from src.rag_cache.retriever import get_current_policy_version, retrieve


def run_recall_eval(golden_path: Path = EVAL_DIR / "golden_rag.json") -> dict[str, float]:
    """Evaluate Recall@3 and expected keyword coverage against golden_rag.json."""
    cases = json.loads(golden_path.read_text(encoding="utf-8"))
    recalls: list[float] = []
    kw_hits = 0

    for case in cases:
        chunks = retrieve(case["query"])
        got_files = {ch.source_file for ch in chunks}
        expected_docs = set(case["expected_docs"])
        recall = len(got_files & expected_docs) / max(1, len(expected_docs))
        recalls.append(recall)

        combined_text = " ".join(ch.content.lower() for ch in chunks)
        kw_ok = all(kw.lower() in combined_text for kw in case["expected_keywords"])
        if kw_ok:
            kw_hits += 1

        doc_summary = [(ch.doc_id, ch.source_file, ch.score) for ch in chunks]
        print(
            f"{case['id']}: recall@3={recall:.2f} | kw_ok={kw_ok} | docs={doc_summary}"
        )

    avg_recall = sum(recalls) / max(1, len(recalls))
    kw_rate = kw_hits / max(1, len(cases))
    print(f"\nAVG Recall@3: {avg_recall:.4f} | Keyword Hit: {kw_hits}/{len(cases)} ({kw_rate:.2%})")
    return {"avg_recall_at_3": avg_recall, "keyword_hit_rate": kw_rate}


def run_unit_checks() -> None:
    """Smoke-test OutputCache (Exact + Semantic + Route guard + Invalidation) & CitationChecker."""
    pv = get_current_policy_version()
    cache = PolicyOutputCache(db_path=":memory:")

    q = "Tôi mua hàng bị lỗi kỹ thuật thì được đổi trả trong bao nhiêu ngày?"
    assert cache.get(q, pv, RouteType.POLICY) is None
    assert cache.set(q, pv, RouteType.ORDER_RETURN, "Should not cache", ["doc#1"]) is False
    assert cache.set(q, pv, RouteType.POLICY, "Trong 7 ngày [doc#1].", ["doc#1"]) is True

    exact_hit = cache.get(q, pv, RouteType.POLICY)
    assert exact_hit is not None and exact_hit.hit_type == "exact"

    sem_query = "Tôi mua hàng bị lỗi kỹ thuật thì được đổi trả trong bao nhiêu ngày ạ?"
    sem_hit = cache.get(sem_query, pv, RouteType.POLICY)
    assert sem_hit is not None and sem_hit.hit_type == "semantic"
    assert cache.get(q, "old_version", RouteType.POLICY) is None
    print(
        f"Cache test OK | exact={exact_hit.hit_type} | "
        f"semantic={sem_hit.hit_type if sem_hit else 'miss'} "
        f"(score={sem_hit.score if sem_hit else 'n/a'})"
    )
    cache.close()

    sample_chunks = retrieve(q)
    ok_res = verify_citations(
        f"Bạn được đổi trả trong 7 ngày [{sample_chunks[0].doc_id}].",
        sample_chunks,
    )
    miss_res = verify_citations("Bạn được đổi trả trong 7 ngày.", sample_chunks)
    bad_res = verify_citations("Bạn được đổi trả trong 7 ngày [doc#999].", sample_chunks)

    assert ok_res.is_valid is True
    assert miss_res.is_valid is False and miss_res.missing_citations is True
    assert bad_res.is_valid is False and "doc#999" in bad_res.invalid_citations

    fixed = strip_or_fix_citations("Bạn được đổi trả trong 7 ngày [doc#999].", sample_chunks)
    assert verify_citations(fixed, sample_chunks).is_valid is True
    print("Citation checker test OK")


if __name__ == "__main__":
    run_recall_eval()
    print("-" * 60)
    run_unit_checks()
