from src.rag_cache.citation_checker import (
    CitationCheckResult,
    extract_citations,
    strip_or_fix_citations,
    verify_citations,
)
from src.rag_cache.output_cache import CacheHit, PolicyOutputCache


def __getattr__(name):
    # Citation checks and SQLite cache reads work without loading the vector index.
    from importlib import import_module
    if name in {"ingest_policies", "load_documents"}:
        return getattr(import_module(".ingest", __name__), name)
    if name in {"PolicyRetriever", "get_current_policy_version", "get_retriever", "retrieve"}:
        return getattr(import_module(".retriever", __name__), name)
    raise AttributeError(name)

__all__ = [
    "CacheHit",
    "CitationCheckResult",
    "PolicyOutputCache",
    "PolicyRetriever",
    "extract_citations",
    "get_current_policy_version",
    "get_retriever",
    "ingest_policies",
    "load_documents",
    "retrieve",
    "strip_or_fix_citations",
    "verify_citations",
]
