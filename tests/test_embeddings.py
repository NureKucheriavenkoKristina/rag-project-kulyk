"""Unit tests for Lab 3 embeddings, ChromaDB metadata, and Recall@k evaluation."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.config import PROJECT_ROOT
from src.embeddings.evaluate import compute_retrieval_metrics, load_eval_set
from src.embeddings.index import distance_to_similarity, load_chunks_jsonl, serialize_chunk_metadata


class TestEmbeddingsAndEval(unittest.TestCase):
    def test_eval_set_integrity_against_corpus(self) -> None:
        eval_path = PROJECT_ROOT / "tests" / "eval-set.jsonl"
        chunks_path = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
        self.assertTrue(eval_path.exists(), "tests/eval-set.jsonl must exist")
        self.assertTrue(chunks_path.exists(), "data/processed/chunks.jsonl must exist")

        eval_pairs = load_eval_set(eval_path)
        self.assertGreaterEqual(len(eval_pairs), 15)
        self.assertLessEqual(len(eval_pairs), 25)

        chunk_ids = {c["chunk_id"] for c in load_chunks_jsonl(chunks_path)}
        seen_qids: set[str] = set()
        for pair in eval_pairs:
            self.assertNotIn(pair["query_id"], seen_qids)
            seen_qids.add(pair["query_id"])
            self.assertTrue(pair["query"].strip())
            self.assertIn(
                pair["relevant_chunk_id"],
                chunk_ids,
                f"Eval target {pair['relevant_chunk_id']} missing from chunks.jsonl",
            )

    def test_compute_retrieval_metrics(self) -> None:
        # 4 queries: ranks 1, 3, 8, None
        metrics = compute_retrieval_metrics([1, 3, 8, None])
        self.assertAlmostEqual(metrics["recall_at_1"], 0.25)
        self.assertAlmostEqual(metrics["recall_at_5"], 0.50)
        self.assertAlmostEqual(metrics["recall_at_10"], 0.75)
        expected_mrr = (1.0 + 1.0 / 3.0 + 1.0 / 8.0) / 4.0
        self.assertAlmostEqual(metrics["mrr_at_10"], round(expected_mrr, 4))

    def test_serialize_chunk_metadata_primitives(self) -> None:
        sample = {
            "chunk_id": "arXiv:2412.20635#chunk_0",
            "chunk_uid": "886f71a12af4b1ee",
            "doc_id": "arXiv:2412.20635",
            "chunk_index": 0,
            "total_chunks": 2,
            "title": "NetFlowGen",
            "word_count": 200,
            "char_count": 1528,
            "year": 2024,
            "published": "2024-12-30T00:47:49Z",
            "primary_category": "cs.LG",
            "categories": ["cs.LG", "cs.AI"],
            "url": "https://arxiv.org/abs/2412.20635",
            "license": "CC0-1.0",
        }
        meta = serialize_chunk_metadata(sample)
        self.assertEqual(meta["categories"], "cs.LG, cs.AI")
        for val in meta.values():
            self.assertIsInstance(val, (str, int, float, bool))

    def test_distance_to_similarity(self) -> None:
        self.assertAlmostEqual(distance_to_similarity(0.15, "cosine"), 0.85)
        self.assertAlmostEqual(distance_to_similarity(0.20, "ip"), 0.80)
        self.assertAlmostEqual(distance_to_similarity(0.40, "l2"), 0.80)


if __name__ == "__main__":
    unittest.main()
