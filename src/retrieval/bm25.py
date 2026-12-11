"""Sparse lexical retrieval using BM25Okapi over Lab 2 JSONL chunks (Lab 4, Task 2)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from src.config import load_config, resolve_project_path
from src.embeddings.index import load_chunks_jsonl

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[-.:/][a-zA-Z0-9]+)*")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize scientific ML text for BM25 while preserving exact compound terms.

    Keeps full compound terms (e.g., 'llama-3-8b', '3-bit', 'n:m', 'cs.lg') AND
    adds their alphanumeric sub-components so both exact acronyms and component
    words match reliably.
    """
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        tok = match.group(0)
        tokens.append(tok)
        if "-" in tok or ":" in tok or "/" in tok:
            raw_parts = re.split(r"[-:/]", tok)
            if len(raw_parts) > 1:
                tokens.extend(p for p in raw_parts if len(p) >= 2)
    return tokens


class BM25Retriever:
    """In-memory BM25Okapi lexical retriever over the chunked corpus."""

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self.tokenized_corpus = [tokenize_for_bm25(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    @classmethod
    def from_jsonl(cls, chunks_path: Path) -> "BM25Retriever":
        return cls(load_chunks_jsonl(chunks_path))

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Return top-K chunks ranked by BM25Okapi lexical relevance."""
        query_tokens = tokenize_for_bm25(query)
        if not query_tokens or not self.chunks:
            return []

        scores = np.asarray(self.bm25.get_scores(query_tokens), dtype=np.float64)
        k = min(top_k, len(self.chunks))
        # Sort descending by score, deterministic tie-break by index
        top_indices = np.argsort(-scores, kind="stable")[:k]

        results: list[dict[str, Any]] = []
        for rank, idx in enumerate(top_indices, start=1):
            score = float(scores[int(idx)])
            chunk = self.chunks[int(idx)]
            results.append(
                {
                    "rank": rank,
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["doc_id"],
                    "chunk_index": chunk["chunk_index"],
                    "year": chunk.get("year", 0),
                    "primary_category": chunk.get("primary_category", ""),
                    "title": chunk.get("title", ""),
                    "url": chunk.get("url", ""),
                    "text": chunk["text"],
                    "score": round(score, 4),
                    "method": "bm25",
                }
            )
        return results


def bm25_search(
    query: str,
    top_k: int = 5,
    retriever: BM25Retriever | None = None,
    config_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Functional wrapper for sparse BM25 search over the prepared corpus."""
    if retriever is None:
        cfg = load_config(config_path)
        chunks_path = resolve_project_path(cfg["dataset"]["chunks_output_path"])
        retriever = BM25Retriever.from_jsonl(chunks_path)
    return retriever.search(query, top_k=top_k)
