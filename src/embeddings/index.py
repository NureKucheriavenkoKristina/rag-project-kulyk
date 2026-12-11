"""ChromaDB persistent HNSW vector index builder and dense retriever (Lab 3, Tasks 3 & 4)."""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import chromadb
from chromadb.api.client import SharedSystemClient
import numpy as np

from src.embeddings.encoder import EmbeddingEncoder


def to_chroma_safe_path(directory: Path) -> str:
    """Return an ASCII-safe path for ChromaDB's C++ HNSW reader on Windows.

    When the repository resides under a path with non-ASCII characters (e.g. Cyrillic),
    ChromaDB's native hnswlib reader can fail to reopen persisted binary segments.
    Using Windows 8.3 short paths (GetShortPathNameW) avoids encoding mismatches while
    pointing to the exact same directory.
    """
    resolved = directory.resolve()
    path_str = str(resolved)
    if os.name == "nt" and not path_str.isascii():
        resolved.mkdir(parents=True, exist_ok=True)
        buf = ctypes.create_unicode_buffer(1024)
        res = ctypes.windll.kernel32.GetShortPathNameW(path_str, buf, 1024)
        if res and buf.value:
            return buf.value
    return path_str


def load_chunks_jsonl(chunks_path: Path) -> list[dict[str, Any]]:
    """Read all chunk records from Lab 2 JSONL corpus."""
    chunks: list[dict[str, Any]] = []
    with chunks_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def serialize_chunk_metadata(chunk: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Convert a chunk record into ChromaDB-compatible primitive metadata."""
    categories = chunk.get("categories", [])
    cat_str = ", ".join(categories) if isinstance(categories, list) else str(categories)
    return {
        "chunk_id": str(chunk["chunk_id"]),
        "chunk_uid": str(chunk.get("chunk_uid", "")),
        "doc_id": str(chunk["doc_id"]),
        "chunk_index": int(chunk["chunk_index"]),
        "total_chunks": int(chunk.get("total_chunks", 1)),
        "title": str(chunk.get("title", "")),
        "word_count": int(chunk.get("word_count", 0)),
        "char_count": int(chunk.get("char_count", 0)),
        "year": int(chunk["year"]) if chunk.get("year") is not None else 0,
        "published": str(chunk.get("published", "")),
        "primary_category": str(chunk.get("primary_category", "")),
        "categories": cat_str,
        "url": str(chunk.get("url", "")),
        "license": str(chunk.get("license", "CC0-1.0")),
    }


def distance_to_similarity(distance: float, space: str = "cosine") -> float:
    """Convert ChromaDB distance value into an intuitive higher-is-better similarity score."""
    if space == "cosine":
        # Chroma cosine distance = 1 - cosine_similarity
        return round(1.0 - float(distance), 4)
    if space == "ip":
        # Chroma ip distance = 1 - dot_product
        return round(1.0 - float(distance), 4)
    if space == "l2":
        # Squared L2 distance on unit vectors: d^2 = 2 - 2*cos_sim -> cos_sim = 1 - d^2 / 2
        return round(1.0 - float(distance) / 2.0, 4)
    return round(-float(distance), 4)


def get_directory_size_bytes(directory: Path) -> int:
    """Recursively compute total disk usage of a directory in bytes."""
    if not directory.exists():
        return 0
    return sum(p.stat().st_size for p in directory.rglob("*") if p.is_file())


def build_chroma_index(
    chunks: list[dict[str, Any]],
    embeddings: np.ndarray,
    persist_directory: Path,
    collection_name: str = "arxiv_cs_lg",
    space: str = "cosine",
    hnsw_m: int = 16,
    hnsw_construction_ef: int = 200,
    hnsw_search_ef: int = 100,
    upsert_batch_size: int = 500,
    recreate: bool = True,
) -> dict[str, Any]:
    """Create or rebuild a persistent ChromaDB HNSW collection with full chunk metadata."""
    if recreate and persist_directory.exists():
        shutil.rmtree(persist_directory)
    persist_directory.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=to_chroma_safe_path(persist_directory))

    hnsw_metadata: dict[str, Any] = {
        "hnsw:space": space,
        "hnsw:M": int(hnsw_m),
        "hnsw:construction_ef": int(hnsw_construction_ef),
        "hnsw:search_ef": int(hnsw_search_ef),
    }

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata=hnsw_metadata,
    )

    t0 = time.perf_counter()
    total = len(chunks)
    for start in range(0, total, upsert_batch_size):
        end = min(start + upsert_batch_size, total)
        batch_chunks = chunks[start:end]
        batch_ids = [c["chunk_id"] for c in batch_chunks]
        batch_docs = [c["text"] for c in batch_chunks]
        batch_metas = [serialize_chunk_metadata(c) for c in batch_chunks]
        batch_vecs = embeddings[start:end].tolist()

        collection.upsert(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_metas,
            embeddings=batch_vecs,
        )

    build_seconds = time.perf_counter() - t0
    count = collection.count()
    disk_bytes = get_directory_size_bytes(persist_directory)
    disk_mb = round(disk_bytes / (1024 * 1024), 2)

    try:
        client._system.stop()
        SharedSystemClient.clear_system_cache()
    except Exception:
        pass

    stats = {
        "collection_name": collection_name,
        "persist_directory": str(persist_directory),
        "num_vectors": int(count),
        "dimension": int(embeddings.shape[1]),
        "space": space,
        "hnsw_m": int(hnsw_m),
        "hnsw_construction_ef": int(hnsw_construction_ef),
        "hnsw_search_ef": int(hnsw_search_ef),
        "index_build_seconds": round(build_seconds, 2),
        "disk_size_bytes": int(disk_bytes),
        "disk_size_mb": disk_mb,
    }
    print(
        f"[index] Built ChromaDB '{collection_name}': {count} vectors (dim={stats['dimension']}), "
        f"space={space}, M={hnsw_m}, ef_c={hnsw_construction_ef}, ef_s={hnsw_search_ef}, "
        f"time={build_seconds:.2f}s, disk={disk_mb} MB",
        flush=True,
    )
    return stats


class DenseRetriever:
    """Query interface over a persisted ChromaDB vector index."""

    def __init__(
        self,
        persist_directory: Path,
        collection_name: str = "arxiv_cs_lg",
        encoder: EmbeddingEncoder | None = None,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        normalize_embeddings: bool = True,
    ) -> None:
        if not persist_directory.exists():
            raise FileNotFoundError(
                f"Vector index directory not found: {persist_directory}. "
                "Run 'python -m src.cli build-index' first."
            )
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.client = chromadb.PersistentClient(path=to_chroma_safe_path(persist_directory))
        self.collection = self.client.get_collection(name=collection_name)
        meta = self.collection.metadata or {}
        self.space = str(meta.get("hnsw:space", "cosine"))
        self.encoder = encoder or EmbeddingEncoder(
            model_name=model_name,
            device=device,
            normalize_embeddings=normalize_embeddings,
        )

    def close(self) -> None:
        """Release underlying ChromaDB SQLite/HNSW handles (important on Windows)."""
        try:
            self.client._system.stop()
            SharedSystemClient.clear_system_cache()
        except Exception:
            pass

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """Encode `query` and return top-K nearest chunks with similarity scores and metadata."""
        q_vec = self.encoder.encode_query(query)
        return self.search_by_vector(q_vec, top_k=top_k)

    def search_by_vector(self, query_vector: list[float], top_k: int = 5) -> list[dict[str, Any]]:
        """Query ChromaDB with a precomputed query embedding vector."""
        raw = self.collection.query(
            query_embeddings=[query_vector],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )
        ids = raw["ids"][0]
        docs = raw["documents"][0]
        metas = raw["metadatas"][0]
        dists = raw["distances"][0]

        results: list[dict[str, Any]] = []
        for rank, (cid, doc_text, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
            results.append(
                {
                    "rank": rank,
                    "chunk_id": cid,
                    "doc_id": meta.get("doc_id", ""),
                    "chunk_index": meta.get("chunk_index", 0),
                    "year": meta.get("year", 0),
                    "primary_category": meta.get("primary_category", ""),
                    "title": meta.get("title", ""),
                    "url": meta.get("url", ""),
                    "distance": round(float(dist), 4),
                    "similarity": distance_to_similarity(float(dist), space=self.space),
                    "text": doc_text,
                }
            )
        return results
