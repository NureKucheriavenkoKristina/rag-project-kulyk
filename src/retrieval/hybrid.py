"""Hybrid search combining Dense (ChromaDB) and Sparse (BM25) via Reciprocal Rank Fusion (Lab 4, Task 3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import load_config, resolve_project_path
from src.embeddings.index import DenseRetriever, load_chunks_jsonl
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.dense import dense_search


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    k: int = 60,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Merge multiple ranked retrieval lists using Reciprocal Rank Fusion (Cormack et al., 2009).

    RRF(d) = sum_i 1 / (k + rank_i(d)), where rank_i(d) is 1-based.
    """
    if k <= 0:
        raise ValueError("RRF constant k must be positive")

    fused_scores: dict[str, float] = {}
    chunk_records: dict[str, dict[str, Any]] = {}
    rank_details: dict[str, dict[str, Any]] = {}

    for result_list in ranked_lists:
        for pos, item in enumerate(result_list, start=1):
            cid = item["chunk_id"]
            rank_val = int(item.get("rank", pos))
            fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (k + rank_val)

            if cid not in chunk_records:
                chunk_records[cid] = item
                rank_details[cid] = {}

            method = str(item.get("method", "unknown"))
            rank_details[cid][f"{method}_rank"] = rank_val
            rank_details[cid][f"{method}_score"] = item.get("score", 0.0)

    sorted_ids = sorted(
        fused_scores.keys(),
        key=lambda cid: (
            -fused_scores[cid],
            min(
                rank_details[cid].get("dense_rank", 10**6),
                rank_details[cid].get("bm25_rank", 10**6),
            ),
            cid,
        ),
    )[:top_k]

    merged: list[dict[str, Any]] = []
    for final_rank, cid in enumerate(sorted_ids, start=1):
        base = chunk_records[cid]
        details = rank_details[cid]
        merged.append(
            {
                "rank": final_rank,
                "chunk_id": cid,
                "doc_id": base["doc_id"],
                "chunk_index": base["chunk_index"],
                "year": base.get("year", 0),
                "primary_category": base.get("primary_category", ""),
                "title": base.get("title", ""),
                "url": base.get("url", ""),
                "text": base["text"],
                "score": round(fused_scores[cid], 6),
                "rrf_score": round(fused_scores[cid], 6),
                "dense_rank": details.get("dense_rank"),
                "dense_score": details.get("dense_score"),
                "bm25_rank": details.get("bm25_rank"),
                "bm25_score": details.get("bm25_score"),
                "method": "hybrid_rrf",
            }
        )
    return merged


class HybridRetriever:
    """Unified interface holding both Dense (ChromaDB) and Sparse (BM25) retrievers."""

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
        candidate_k: int = 25,
    ) -> None:
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = int(rrf_k)
        self.candidate_k = int(candidate_k)

    @classmethod
    def from_config(cls, config_path: str | Path | None = None) -> "HybridRetriever":
        cfg = load_config(config_path)
        emb_cfg = cfg["embeddings"]
        vs_cfg = cfg["vector_store"]
        ret_cfg = cfg.get("retrieval", {})

        chunks_path = resolve_project_path(cfg["dataset"]["chunks_output_path"])
        chunks = load_chunks_jsonl(chunks_path)

        dense = DenseRetriever(
            persist_directory=resolve_project_path(vs_cfg["persist_directory"]),
            collection_name=vs_cfg["collection_name"],
            model_name=emb_cfg["model_name"],
            device=emb_cfg.get("device", "cpu"),
            normalize_embeddings=bool(emb_cfg.get("normalize_embeddings", True)),
        )
        bm25 = BM25Retriever(chunks)
        return cls(
            dense_retriever=dense,
            bm25_retriever=bm25,
            rrf_k=int(ret_cfg.get("rrf_k", 60)),
            candidate_k=int(ret_cfg.get("candidate_k", 25)),
        )

    def close(self) -> None:
        self.dense_retriever.close()

    def search_dense(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        return dense_search(query, top_k=top_k, retriever=self.dense_retriever)

    def search_bm25(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        return self.bm25_retriever.search(query, top_k=top_k)

    def search_hybrid(self, query: str, top_k: int = 5, rrf_k: int | None = None) -> list[dict[str, Any]]:
        pool_k = max(self.candidate_k, top_k * 4)
        dense_hits = self.search_dense(query, top_k=pool_k)
        bm25_hits = self.search_bm25(query, top_k=pool_k)
        return reciprocal_rank_fusion(
            [dense_hits, bm25_hits],
            k=rrf_k if rrf_k is not None else self.rrf_k,
            top_k=top_k,
        )

    def search(self, query: str, top_k: int = 5, mode: str = "hybrid") -> list[dict[str, Any]]:
        if mode == "dense":
            return self.search_dense(query, top_k=top_k)
        if mode == "bm25":
            return self.search_bm25(query, top_k=top_k)
        if mode == "hybrid":
            return self.search_hybrid(query, top_k=top_k)
        raise ValueError(f"Unsupported retrieval mode: {mode}")


def hybrid_search(
    query: str,
    top_k: int = 5,
    rrf_k: int = 60,
    retriever: HybridRetriever | None = None,
    config_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Functional wrapper for hybrid search using Reciprocal Rank Fusion (k=60)."""
    owned = False
    if retriever is None:
        retriever = HybridRetriever.from_config(config_path)
        owned = True
    try:
        return retriever.search_hybrid(query, top_k=top_k, rrf_k=rrf_k)
    finally:
        if owned:
            retriever.close()
