from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field

from src.core.config import (
    EMBEDDING_MODEL,
    POLICY_CACHE_DB,
    SEMANTIC_CACHE_THRESHOLD,
)
from src.core.contracts import RetrievedChunk, RouteType
from src.rag_cache.citation_checker import verify_citations


class CacheHit(BaseModel):
    reply: str
    citations: list[str] = Field(default_factory=list)
    policy_version: str
    hit_type: Literal["exact", "semantic"]
    score: float = 1.0


def _normalize_query(query: str) -> str:
    return " ".join(query.strip().lower().split())


def _is_policy_route(route: RouteType | str) -> bool:
    if isinstance(route, RouteType):
        return route == RouteType.POLICY
    return str(route).strip().lower() == RouteType.POLICY.value


class PolicyOutputCache:
    """Two-tier (Exact + Semantic >= 0.95) SQLite output cache for the POLICY route only."""

    def __init__(
        self,
        db_path: str | Path = POLICY_CACHE_DB,
        threshold: float = SEMANTIC_CACHE_THRESHOLD,
        embedding_model_name: str = EMBEDDING_MODEL,
        ttl_seconds: float | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self.threshold = threshold
        self.embedding_model_name = embedding_model_name
        self.ttl_seconds = ttl_seconds

        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS policy_cache (
                cache_key TEXT PRIMARY KEY,
                policy_version TEXT NOT NULL,
                normalized_query TEXT NOT NULL,
                embedding BLOB NOT NULL,
                reply TEXT NOT NULL,
                citations TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_policy_version ON policy_cache (policy_version)"
        )
        self._conn.commit()

    def _make_key(self, normalized_query: str, policy_version: str) -> str:
        raw = f"{policy_version}:{normalized_query}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _encode_query(self, query: str) -> np.ndarray:
        from src.rag_cache.ingest import get_embedding_model
        model = get_embedding_model(self.embedding_model_name)
        vec = model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )[0]
        return vec.astype(np.float32)

    def get(
        self,
        query: str,
        policy_version: str,
        route: RouteType | str = RouteType.POLICY,
    ) -> CacheHit | None:
        """Look up query in Exact Cache first, then Semantic Cache (>= threshold)."""
        if not _is_policy_route(route) or not query or not query.strip():
            return None

        norm_q = _normalize_query(query)
        cache_key = self._make_key(norm_q, policy_version)

        # 1. Exact cache lookup
        row = self._conn.execute(
            "SELECT reply, citations, created_at FROM policy_cache WHERE cache_key = ? AND policy_version = ?",
            (cache_key, policy_version),
        ).fetchone()
        if row is not None:
            reply_val, citations_json, created_at = row
            if self.ttl_seconds is None or (time.time() - created_at) <= self.ttl_seconds:
                return CacheHit(
                    reply=reply_val,
                    citations=json.loads(citations_json),
                    policy_version=policy_version,
                    hit_type="exact",
                    score=1.0,
                )

        # 2. Semantic cache lookup (cosine similarity >= threshold within same policy_version)
        rows = self._conn.execute(
            "SELECT embedding, reply, citations, created_at FROM policy_cache WHERE policy_version = ?",
            (policy_version,),
        ).fetchall()
        if not rows:
            return None

        now = time.time()
        q_vec = self._encode_query(norm_q)
        best_score = -1.0
        best_row: tuple[str, str] | None = None

        for emb_blob, reply, citations_json, created_at in rows:
            if self.ttl_seconds is not None and (now - created_at) > self.ttl_seconds:
                continue
            entry_vec = np.frombuffer(emb_blob, dtype=np.float32)
            if entry_vec.shape != q_vec.shape:
                continue
            score = float(np.dot(q_vec, entry_vec))
            if score > best_score:
                best_score = score
                best_row = (reply, citations_json)

        if best_row is not None and best_score >= self.threshold:
            return CacheHit(
                reply=best_row[0],
                citations=json.loads(best_row[1]),
                policy_version=policy_version,
                hit_type="semantic",
                score=round(best_score, 4),
            )

        return None

    def set(
        self,
        query: str,
        policy_version: str,
        route: RouteType | str,
        reply: str,
        citations: list[str] | None = None,
        retrieved_chunks: list[RetrievedChunk] | None = None,
    ) -> bool:
        """Store a verified POLICY response in the cache. Returns True if stored."""
        if not _is_policy_route(route) or not query or not query.strip() or not reply.strip():
            return False

        if retrieved_chunks is not None:
            check = verify_citations(reply, retrieved_chunks)
            if not check.is_valid:
                return False
            if citations is None:
                citations = check.citations

        norm_q = _normalize_query(query)
        cache_key = self._make_key(norm_q, policy_version)
        q_vec = self._encode_query(norm_q)

        self._conn.execute(
            """
            INSERT OR REPLACE INTO policy_cache (
                cache_key, policy_version, normalized_query, embedding, reply, citations, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                cache_key,
                policy_version,
                norm_q,
                q_vec.tobytes(),
                reply,
                json.dumps(citations or [], ensure_ascii=False),
                time.time(),
            ),
        )
        self._conn.commit()
        return True

    def invalidate_old(self, current_policy_version: str) -> int:
        """Delete cached entries whose policy_version differs from current_policy_version."""
        cur = self._conn.execute(
            "DELETE FROM policy_cache WHERE policy_version != ?",
            (current_policy_version,),
        )
        self._conn.commit()
        return cur.rowcount

    def clear(self) -> None:
        """Remove all entries from the cache."""
        self._conn.execute("DELETE FROM policy_cache")
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()
