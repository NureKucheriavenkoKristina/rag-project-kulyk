"""Fixed-size overlapping chunking pipeline for RAG indexing (Lab 2, Tasks 3 & 4).

Splits each cleaned document into fixed-size word windows (200–500 tokens/words)
with 10–20% overlap and attaches stable identifiers and citation metadata.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def compute_chunk_uid(doc_id: str, chunk_index: int, text: str) -> str:
    """Return a deterministic 16-char SHA-256 hex digest for a chunk."""
    payload = f"{doc_id}|{chunk_index}|{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def chunk_text_by_words(
    text: str,
    chunk_size: int = 200,
    overlap_ratio: float = 0.15,
) -> list[str]:
    """Split text into fixed-size word chunks with configurable overlap (10–20%).

    Guarantees 100% coverage of document words without dropping trailing tokens.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not (0.0 <= overlap_ratio < 1.0):
        raise ValueError("overlap_ratio must be in [0.0, 1.0)")

    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [" ".join(words)]

    overlap_words = int(round(chunk_size * overlap_ratio))
    step = max(1, chunk_size - overlap_words)

    chunks: list[str] = []
    start = 0
    n_words = len(words)
    while start < n_words:
        end = min(start + chunk_size, n_words)
        chunks.append(" ".join(words[start:end]))
        if end >= n_words:
            break
        start += step

    return chunks


def chunk_corpus(
    cleaned_path: Path,
    chunks_path: Path,
    chunk_size: int = 200,
    overlap_ratio: float = 0.15,
) -> dict[str, Any]:
    """Read cleaned JSONL documents, split into overlapping chunks, and save as JSONL."""
    chunks_path.parent.mkdir(parents=True, exist_ok=True)

    overlap_words = int(round(chunk_size * overlap_ratio))
    step_words = max(1, chunk_size - overlap_words)

    total_docs = 0
    total_chunks = 0
    multi_chunk_docs = 0
    chunk_word_counts: list[int] = []
    chunk_char_counts: list[int] = []

    with (
        cleaned_path.open("r", encoding="utf-8") as in_fh,
        chunks_path.open("w", encoding="utf-8") as out_fh,
    ):
        for line in in_fh:
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            total_docs += 1

            doc_id = doc["doc_id"]
            text = doc["text"]
            text_chunks = chunk_text_by_words(
                text,
                chunk_size=chunk_size,
                overlap_ratio=overlap_ratio,
            )
            n_chunks = len(text_chunks)
            if n_chunks > 1:
                multi_chunk_docs += 1

            for idx, chunk_text in enumerate(text_chunks):
                chunk_id = f"{doc_id}#chunk_{idx}"
                chunk_uid = compute_chunk_uid(doc_id, idx, chunk_text)
                w_count = len(chunk_text.split())
                c_count = len(chunk_text)

                record = {
                    "chunk_id": chunk_id,
                    "chunk_uid": chunk_uid,
                    "doc_id": doc_id,
                    "chunk_index": idx,
                    "total_chunks": n_chunks,
                    "title": doc.get("title", ""),
                    "text": chunk_text,
                    "word_count": w_count,
                    "char_count": c_count,
                    "year": doc.get("year"),
                    "published": doc.get("published", ""),
                    "primary_category": doc.get("primary_category", ""),
                    "categories": doc.get("categories", []),
                    "url": doc.get("url", ""),
                    "license": doc.get("license", "CC0-1.0"),
                }
                out_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_chunks += 1
                chunk_word_counts.append(w_count)
                chunk_char_counts.append(c_count)

    file_size_bytes = chunks_path.stat().st_size if chunks_path.exists() else 0
    avg_words = sum(chunk_word_counts) / total_chunks if total_chunks else 0.0
    avg_chars = sum(chunk_char_counts) / total_chunks if total_chunks else 0.0

    summary = {
        "input_docs": total_docs,
        "total_chunks": total_chunks,
        "multi_chunk_docs": multi_chunk_docs,
        "multi_chunk_ratio": round(multi_chunk_docs / total_docs, 4) if total_docs else 0.0,
        "chunk_size_words": chunk_size,
        "overlap_ratio": overlap_ratio,
        "overlap_words": overlap_words,
        "step_words": step_words,
        "avg_chunk_words": round(avg_words, 2),
        "avg_chunk_chars": round(avg_chars, 2),
        "min_chunk_words": min(chunk_word_counts) if chunk_word_counts else 0,
        "max_chunk_words": max(chunk_word_counts) if chunk_word_counts else 0,
        "output_file_bytes": file_size_bytes,
        "output_file_mb": round(file_size_bytes / (1024 * 1024), 2),
    }

    print(
        f"[chunk] Docs: {total_docs} -> Chunks: {total_chunks} "
        f"(avg={summary['avg_chunk_words']} words, multi_chunk={multi_chunk_docs}, "
        f"size={summary['output_file_mb']} MB)",
        flush=True,
    )
    return summary
