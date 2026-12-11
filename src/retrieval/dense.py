"""Dense vector retrieval wrapper over Lab 3 ChromaDB HNSW index (Lab 4, Task 1)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import load_config, resolve_project_path
from src.embeddings.index import DenseRetriever


def dense_search(
    query: str,
    top_k: int = 5,
    retriever: DenseRetriever | None = None,
    config_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return top-K chunks via dense semantic search in ChromaDB."""
    owned = False
    if retriever is None:
        cfg = load_config(config_path)
        emb_cfg = cfg["embeddings"]
        vs_cfg = cfg["vector_store"]
        retriever = DenseRetriever(
            persist_directory=resolve_project_path(vs_cfg["persist_directory"]),
            collection_name=vs_cfg["collection_name"],
            model_name=emb_cfg["model_name"],
            device=emb_cfg.get("device", "cpu"),
            normalize_embeddings=bool(emb_cfg.get("normalize_embeddings", True)),
        )
        owned = True

    try:
        raw_hits = retriever.search(query, top_k=top_k)
        results: list[dict[str, Any]] = []
        for hit in raw_hits:
            results.append(
                {
                    "rank": hit["rank"],
                    "chunk_id": hit["chunk_id"],
                    "doc_id": hit["doc_id"],
                    "chunk_index": hit["chunk_index"],
                    "year": hit["year"],
                    "primary_category": hit["primary_category"],
                    "title": hit["title"],
                    "url": hit["url"],
                    "text": hit["text"],
                    "score": hit["similarity"],
                    "distance": hit["distance"],
                    "method": "dense",
                }
            )
        return results
    finally:
        if owned:
            retriever.close()
