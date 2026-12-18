from __future__ import annotations

import hashlib
import json
import pickle
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.core.config import EMBEDDING_MODEL, INDEX_DIR, POLICIES_DIR

SUPPORTED_EXTENSIONS = {".md", ".txt"}


def _extract_title(content: str, fallback: str) -> str:
    """Return the first Markdown H1 heading if present, otherwise fallback."""
    for line in content.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            title = stripped[2:].strip()
            if title:
                return title
    return fallback


def tokenize_text(text: str) -> list[str]:
    """Tokenize text for BM25 indexing and querying."""
    return re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def load_documents(policy_dir: str | Path = POLICIES_DIR) -> list[dict[str, Any]]:
    """Load all .md and .txt policy documents from policy_dir with metadata."""
    root = Path(policy_dir)
    if not root.exists():
        raise FileNotFoundError(f"Policy directory not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Policy path is not a directory: {root}")

    files = sorted(
        (
            p
            for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        ),
        key=lambda p: str(p.relative_to(root)).lower(),
    )

    documents: list[dict[str, Any]] = []
    for file_path in files:
        content = file_path.read_text(encoding="utf-8")
        if not content.strip():
            continue

        rel_path = file_path.relative_to(root).as_posix()
        documents.append(
            {
                "content": content,
                "metadata": {
                    "doc_id": file_path.stem,
                    "filename": file_path.name,
                    "source": rel_path,
                    "file_path": str(file_path.resolve()),
                    "extension": file_path.suffix.lower(),
                    "title": _extract_title(content, file_path.stem),
                    "char_count": len(content),
                    "line_count": len(content.splitlines()),
                },
            }
        )

    return documents


def compute_policy_version(documents: list[dict[str, Any]]) -> str:
    """Compute a deterministic SHA-256 fingerprint across all policy documents."""
    hasher = hashlib.sha256()
    for doc in sorted(documents, key=lambda d: d["metadata"]["source"]):
        hasher.update(doc["metadata"]["source"].encode("utf-8"))
        hasher.update(b"\n")
        hasher.update(doc["content"].encode("utf-8"))
        hasher.update(b"\n---\n")
    return hasher.hexdigest()[:12]


def _split_markdown_sections(content: str) -> list[tuple[str, str]]:
    """Split markdown content by H2 headings into (section_heading, section_body)."""
    lines = content.splitlines()
    title = ""
    sections: list[tuple[str, list[str]]] = []
    current_heading = ""
    current_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and not title:
            title = stripped
            continue
        if stripped.startswith("## "):
            if current_lines:
                sections.append((current_heading or title, current_lines))
            current_heading = stripped
            current_lines = [stripped]
        else:
            if stripped or current_lines:
                current_lines.append(line)

    if current_lines:
        sections.append((current_heading or title, current_lines))

    result: list[tuple[str, str]] = []
    for heading, sec_lines in sections:
        body = "\n".join(sec_lines).strip()
        if not body:
            continue
        full_body = f"{title}\n{body}".strip() if title and not body.startswith(title) else body
        result.append((heading.lstrip("# ").strip(), full_body))
    return result


def _split_into_child_texts(
    section_heading: str,
    section_body: str,
    max_chars: int = 320,
    overlap: int = 60,
) -> list[str]:
    """Split a parent section into smaller child chunks while retaining heading context."""
    lines = [ln.strip() for ln in section_body.splitlines() if ln.strip()]
    if not lines:
        return []

    chunks: list[str] = []
    buffer = ""
    for line in lines:
        candidate = f"{buffer}\n{line}".strip() if buffer else line
        if len(candidate) <= max_chars:
            buffer = candidate
        else:
            if buffer:
                chunks.append(buffer)
            if len(line) <= max_chars:
                buffer = f"{section_heading}: {line}" if section_heading and not line.startswith("#") else line
            else:
                step = max(1, max_chars - overlap)
                for start in range(0, len(line), step):
                    part = line[start : start + max_chars].strip()
                    if part:
                        prefix = f"{section_heading}: " if section_heading else ""
                        chunks.append(f"{prefix}{part}")
                buffer = ""
    if buffer:
        chunks.append(buffer)

    return chunks


def build_parent_child_chunks(
    documents: list[dict[str, Any]],
    policy_version: str,
    child_max_chars: int = 320,
    child_overlap: int = 60,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Create parent chunks (tagged with [doc#n]) and child chunks pointing to parents."""
    parents: dict[str, dict[str, Any]] = {}
    children: list[dict[str, Any]] = []
    doc_counter = 0

    for doc in documents:
        source_file = doc["metadata"]["filename"]
        sections = _split_markdown_sections(doc["content"])
        if not sections:
            sections = [(doc["metadata"]["title"], doc["content"].strip())]

        for heading, section_body in sections:
            doc_counter += 1
            doc_id = f"doc#{doc_counter}"
            tagged_content = f"[{doc_id}] {section_body}"

            parents[doc_id] = {
                "doc_id": doc_id,
                "source_file": source_file,
                "heading": heading,
                "content": tagged_content,
                "policy_version": policy_version,
            }

            child_texts = _split_into_child_texts(
                heading,
                section_body,
                max_chars=child_max_chars,
                overlap=child_overlap,
            )
            for c_idx, c_text in enumerate(child_texts, start=1):
                children.append(
                    {
                        "child_id": f"{doc_id}_c{c_idx}",
                        "parent_id": doc_id,
                        "doc_id": doc_id,
                        "source_file": source_file,
                        "content": c_text,
                        "policy_version": policy_version,
                    }
                )

    return parents, children


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str = EMBEDDING_MODEL) -> SentenceTransformer:
    """Load and cache the SentenceTransformer embedding model."""
    return SentenceTransformer(model_name)


def ingest_policies(
    policy_dir: str | Path = POLICIES_DIR,
    index_dir: str | Path = INDEX_DIR,
    embedding_model_name: str = EMBEDDING_MODEL,
) -> dict[str, Any]:
    """Run full ingestion: load policies, chunk parent-child, build FAISS + BM25 indexes."""
    documents = load_documents(policy_dir)
    if not documents:
        raise ValueError(f"No policy documents found in {policy_dir}")

    policy_version = compute_policy_version(documents)
    parents, children = build_parent_child_chunks(documents, policy_version)

    out_dir = Path(index_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Dense Vector Index (FAISS IndexFlatIP on L2-normalized vectors == cosine similarity)
    model = get_embedding_model(embedding_model_name)
    child_texts = [c["content"] for c in children]
    embeddings = model.encode(
        child_texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ).astype(np.float32)

    faiss_index = faiss.IndexFlatIP(embeddings.shape[1])
    faiss_index.add(embeddings)
    faiss.write_index(faiss_index, str(out_dir / "faiss.index"))

    # 2. Sparse BM25 Index
    tokenized_corpus = [tokenize_text(text) for text in child_texts]
    bm25_index = BM25Okapi(tokenized_corpus)
    with (out_dir / "bm25.pkl").open("wb") as f:
        pickle.dump(bm25_index, f)

    # 3. Metadata store
    meta_payload = {
        "policy_version": policy_version,
        "embedding_model": embedding_model_name,
        "parents": parents,
        "children": children,
    }
    (out_dir / "chunks_meta.json").write_text(
        json.dumps(meta_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "policy_version": policy_version,
        "num_docs": len(documents),
        "num_parents": len(parents),
        "num_children": len(children),
        "index_dir": str(out_dir),
    }


if __name__ == "__main__":
    summary = ingest_policies()
    print("Ingestion complete:", json.dumps(summary, ensure_ascii=False))
