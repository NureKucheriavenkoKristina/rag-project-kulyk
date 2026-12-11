"""Dense embedding generation using sentence-transformers (Lab 3, Task 2)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingEncoder:
    """Thin wrapper around SentenceTransformer for encoding corpus chunks and queries."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        normalize_embeddings: bool = True,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.normalize_embeddings = normalize_embeddings
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            print(f"[embeddings] Loading model '{self.model_name}' on {self.device}...", flush=True)
            self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def encode_texts(
        self,
        texts: list[str],
        batch_size: int = 64,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        """Encode a list of texts into a float32 NumPy matrix of shape (N, D)."""
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            convert_to_numpy=True,
            normalize_embeddings=self.normalize_embeddings,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> list[float]:
        """Encode a single natural-language query into a float list."""
        vec = self.encode_texts([query], batch_size=1, show_progress_bar=False)[0]
        return vec.tolist()

    def encode_or_load_corpus(
        self,
        texts: list[str],
        cache_path: Path | None = None,
        batch_size: int = 64,
        force: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Encode corpus texts or load cached float32 embeddings from disk."""
        if cache_path and cache_path.exists() and not force:
            cached = np.load(cache_path)
            if cached.shape[0] == len(texts):
                print(
                    f"[embeddings] Loaded cached embeddings: {cache_path} "
                    f"shape={cached.shape}, dtype={cached.dtype}",
                    flush=True,
                )
                return cached, {
                    "cached": True,
                    "num_vectors": int(cached.shape[0]),
                    "dimension": int(cached.shape[1]),
                    "encode_seconds": 0.0,
                    "chunks_per_second": 0.0,
                }

        t0 = time.perf_counter()
        vectors = self.encode_texts(texts, batch_size=batch_size, show_progress_bar=True)
        elapsed = time.perf_counter() - t0

        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, vectors)

        speed = len(texts) / elapsed if elapsed > 0 else 0.0
        print(
            f"[embeddings] Encoded {vectors.shape[0]} chunks -> dim={vectors.shape[1]} "
            f"in {elapsed:.2f}s ({speed:.1f} chunks/s)",
            flush=True,
        )
        return vectors, {
            "cached": False,
            "num_vectors": int(vectors.shape[0]),
            "dimension": int(vectors.shape[1]),
            "encode_seconds": round(elapsed, 2),
            "chunks_per_second": round(speed, 2),
        }
