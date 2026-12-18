from __future__ import annotations

import json
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import CrossEncoder

from src.core.config import (
    EMBEDDING_MODEL,
    INDEX_DIR,
    RAG_TOP_K_HYBRID,
    RAG_TOP_K_RERANK,
    RERANKER_MODEL,
    TOKEN_BUDGET_CONTEXT,
)
from src.core.contracts import RetrievedChunk
from src.rag_cache.ingest import get_embedding_model, tokenize_text


@lru_cache(maxsize=2)
def _get_reranker(model_name: str = RERANKER_MODEL) -> CrossEncoder | None:
    """Load and cache CrossEncoder reranker; return None if unavailable."""
    try:
        return CrossEncoder(model_name)
    except Exception:
        return None


def _compress_parent_content(
    query: str,
    doc_id: str,
    raw_content: str,
    max_chars: int,
) -> str:
    """Compress a parent chunk while preserving its [doc#n] tag and headings."""
    body = raw_content
    prefix = f"[{doc_id}]"
    if body.startswith(prefix):
        body = body[len(prefix) :].lstrip()

    lines = [ln.strip() for ln in body.splitlines() if ln.strip()]
    if not lines:
        return f"{prefix} {body}".strip()

    if len(raw_content) <= max_chars:
        return raw_content

    query_tokens = set(tokenize_text(query))
    header_lines: list[str] = []
    scored_lines: list[tuple[int, float, str]] = []

    for idx, line in enumerate(lines):
        if line.startswith("#"):
            header_lines.append(line)
            continue
        line_tokens = set(tokenize_text(line))
        overlap = len(query_tokens & line_tokens)
        ratio = overlap / max(1, len(query_tokens))
        scored_lines.append((idx, ratio + 0.01 * overlap, line))

    scored_lines.sort(key=lambda item: (-item[1], item[0]))

    selected_indices: set[int] = set()
    used_chars = len(prefix) + sum(len(h) + 1 for h in header_lines) + 1
    for idx, _score, line in scored_lines:
        if used_chars + len(line) + 1 > max_chars and selected_indices:
            continue
        selected_indices.add(idx)
        used_chars += len(line) + 1
        if len(selected_indices) >= 3 and used_chars >= max_chars * 0.75:
            break

    kept_body = [
        line for idx, _score, line in sorted(scored_lines, key=lambda x: x[0]) if idx in selected_indices
    ]
    combined = "\n".join(header_lines + kept_body).strip()
    return f"{prefix} {combined}".strip()


class PolicyRetriever:
    """Hybrid (FAISS + BM25) + Rerank + Contextual Compression retriever."""

    def __init__(
        self,
        index_dir: str | Path = INDEX_DIR,
        reranker_model_name: str = RERANKER_MODEL,
        use_reranker: bool = True,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.reranker_model_name = reranker_model_name
        self.use_reranker = use_reranker

        meta_path = self.index_dir / "chunks_meta.json"
        faiss_path = self.index_dir / "faiss.index"
        bm25_path = self.index_dir / "bm25.pkl"

        if not (meta_path.exists() and faiss_path.exists() and bm25_path.exists()):
            raise FileNotFoundError(
                f"RAG index files missing in {self.index_dir}. Run ingest_policies() first."
            )

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.policy_version: str = meta["policy_version"]
        self.embedding_model_name: str = meta.get("embedding_model", EMBEDDING_MODEL)
        self.parents: dict[str, dict[str, Any]] = meta["parents"]
        self.children: list[dict[str, Any]] = meta["children"]

        self.faiss_index = faiss.read_index(str(faiss_path))
        with bm25_path.open("rb") as f:
            self.bm25_index = pickle.load(f)

        self.embed_model = get_embedding_model(self.embedding_model_name)

    def _hybrid_search_parents(
        self,
        query: str,
        top_k_hybrid: int = RAG_TOP_K_HYBRID,
    ) -> list[tuple[str, float]]:
        """Run FAISS + BM25 over child chunks, fuse via RRF, and map to parent doc_ids."""
        num_children = len(self.children)
        if num_children == 0:
            return []

        child_k = min(num_children, top_k_hybrid)
        rrf_k = 60
        child_rrf: dict[int, float] = {}

        # 1. Dense search (FAISS)
        q_vec = self.embed_model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).astype(np.float32)
        _scores, dense_indices = self.faiss_index.search(q_vec, child_k)
        for rank, c_idx in enumerate(dense_indices[0], start=1):
            if c_idx < 0:
                continue
            child_rrf[int(c_idx)] = child_rrf.get(int(c_idx), 0.0) + 1.0 / (rrf_k + rank)

        # 2. Sparse search (BM25)
        q_tokens = tokenize_text(query)
        if q_tokens:
            bm25_scores = self.bm25_index.get_scores(q_tokens)
            bm25_ranked = np.argsort(bm25_scores)[::-1][:child_k]
            for rank, c_idx in enumerate(bm25_ranked, start=1):
                if bm25_scores[c_idx] <= 0:
                    continue
                child_rrf[int(c_idx)] = child_rrf.get(int(c_idx), 0.0) + 1.0 / (rrf_k + rank)

        # 3. Map child scores to parent doc_ids (keep max RRF score per parent)
        parent_scores: dict[str, float] = {}
        for c_idx, score in child_rrf.items():
            parent_id = self.children[c_idx]["parent_id"]
            if parent_id not in parent_scores or score > parent_scores[parent_id]:
                parent_scores[parent_id] = score

        ranked_parents = sorted(
            parent_scores.items(), key=lambda item: item[1], reverse=True
        )
        return ranked_parents[:top_k_hybrid]

    def _rerank_parents(
        self,
        query: str,
        candidates: list[tuple[str, float]],
        top_k_rerank: int = RAG_TOP_K_RERANK,
    ) -> list[tuple[str, float]]:
        """Rerank candidate parents using CrossEncoder (or lexical fallback)."""
        if not candidates:
            return []

        reranker = _get_reranker(self.reranker_model_name) if self.use_reranker else None
        if reranker is not None:
            pairs = [(query, self.parents[doc_id]["content"]) for doc_id, _ in candidates]
            scores = reranker.predict(pairs)
            reranked = sorted(
                ((candidates[i][0], float(scores[i])) for i in range(len(candidates))),
                key=lambda item: item[1],
                reverse=True,
            )
            return reranked[:top_k_rerank]

        # Fallback: combine RRF score with normalized query-token overlap
        q_tokens = set(tokenize_text(query))
        fallback_scored: list[tuple[str, float]] = []
        for doc_id, rrf_score in candidates:
            p_tokens = set(tokenize_text(self.parents[doc_id]["content"]))
            overlap = len(q_tokens & p_tokens) / max(1, len(q_tokens))
            fallback_scored.append((doc_id, rrf_score + 0.05 * overlap))
        fallback_scored.sort(key=lambda item: item[1], reverse=True)
        return fallback_scored[:top_k_rerank]

    def retrieve(
        self,
        query: str,
        top_k_hybrid: int = RAG_TOP_K_HYBRID,
        top_k_rerank: int = RAG_TOP_K_RERANK,
        token_budget: int = TOKEN_BUDGET_CONTEXT,
    ) -> list[RetrievedChunk]:
        """Retrieve Top-K policy chunks with [doc#n] tags and contextual compression."""
        if not query or not query.strip():
            return []

        candidates = self._hybrid_search_parents(query, top_k_hybrid=top_k_hybrid)
        top_parents = self._rerank_parents(query, candidates, top_k_rerank=top_k_rerank)
        if not top_parents:
            return []

        # Approximate 1 token ~ 4 characters; divide budget evenly across top chunks
        total_char_budget = max(400, token_budget * 4)
        per_chunk_budget = max(350, total_char_budget // len(top_parents))

        results: list[RetrievedChunk] = []
        for doc_id, score in top_parents:
            parent = self.parents[doc_id]
            compressed = _compress_parent_content(
                query=query,
                doc_id=doc_id,
                raw_content=parent["content"],
                max_chars=per_chunk_budget,
            )
            results.append(
                RetrievedChunk(
                    doc_id=doc_id,
                    source_file=parent["source_file"],
                    content=compressed,
                    score=round(float(score), 4),
                    policy_version=self.policy_version,
                )
            )
        return results


_DEFAULT_RETRIEVER: PolicyRetriever | None = None


def get_retriever(
    index_dir: str | Path = INDEX_DIR,
    force_reload: bool = False,
) -> PolicyRetriever:
    """Return cached PolicyRetriever instance."""
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None or force_reload or Path(index_dir) != _DEFAULT_RETRIEVER.index_dir:
        _DEFAULT_RETRIEVER = PolicyRetriever(index_dir=index_dir)
    return _DEFAULT_RETRIEVER


def retrieve(
    query: str,
    top_k_hybrid: int = RAG_TOP_K_HYBRID,
    top_k_rerank: int = RAG_TOP_K_RERANK,
    index_dir: str | Path = INDEX_DIR,
) -> list[RetrievedChunk]:
    """Convenience function to retrieve policy chunks for a query."""
    return get_retriever(index_dir=index_dir).retrieve(
        query=query,
        top_k_hybrid=top_k_hybrid,
        top_k_rerank=top_k_rerank,
    )


def get_current_policy_version(index_dir: str | Path = INDEX_DIR) -> str:
    """Return the active policy_version from the local index."""
    return get_retriever(index_dir=index_dir).policy_version
