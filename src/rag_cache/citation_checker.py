from __future__ import annotations

import re
from pydantic import BaseModel, Field

from src.core.contracts import RetrievedChunk

CITATION_PATTERN = re.compile(r"\[(doc#\d+)\]")


class CitationCheckResult(BaseModel):
    is_valid: bool
    citations: list[str] = Field(default_factory=list)
    invalid_citations: list[str] = Field(default_factory=list)
    missing_citations: bool = False
    reason: str = "OK"


def extract_citations(text: str) -> list[str]:
    """Extract unique [doc#n] citation IDs in order of appearance."""
    seen: set[str] = set()
    ordered: list[str] = []
    for match in CITATION_PATTERN.findall(text or ""):
        if match not in seen:
            seen.add(match)
            ordered.append(match)
    return ordered


def verify_citations(
    reply: str,
    retrieved_chunks: list[RetrievedChunk],
) -> CitationCheckResult:
    """Verify that reply cites valid [doc#n] tags present in retrieved_chunks."""
    found = extract_citations(reply)
    valid_ids = {chunk.doc_id for chunk in retrieved_chunks}

    if retrieved_chunks and not found:
        return CitationCheckResult(
            is_valid=False,
            citations=[],
            invalid_citations=[],
            missing_citations=True,
            reason="Reply does not contain any [doc#n] citation.",
        )

    invalid = [cid for cid in found if cid not in valid_ids]
    if invalid:
        return CitationCheckResult(
            is_valid=False,
            citations=[cid for cid in found if cid in valid_ids],
            invalid_citations=invalid,
            missing_citations=False,
            reason=f"Hallucinated or out-of-context citations: {invalid}",
        )

    return CitationCheckResult(
        is_valid=True,
        citations=found,
        invalid_citations=[],
        missing_citations=False,
        reason="OK",
    )


def strip_or_fix_citations(
    reply: str,
    retrieved_chunks: list[RetrievedChunk],
) -> str:
    """Remove invalid [doc#n] tags and append the top retrieved [doc#n] if none remain."""
    valid_ids = {chunk.doc_id for chunk in retrieved_chunks}

    def _replace(match: re.Match[str]) -> str:
        doc_id = match.group(1)
        return f"[{doc_id}]" if doc_id in valid_ids else ""

    cleaned = CITATION_PATTERN.sub(_replace, reply or "")
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([.,;:!?])", r"\1", cleaned).strip()

    if retrieved_chunks and not extract_citations(cleaned):
        top_id = retrieved_chunks[0].doc_id
        cleaned = f"{cleaned} [{top_id}]".strip()
    return cleaned
