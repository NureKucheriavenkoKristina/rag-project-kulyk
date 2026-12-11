"""Unit tests for Lab 4 BM25, RRF fusion, citation contract validator, and RAG retry flow."""

from __future__ import annotations

import unittest
from typing import Any

from src.retrieval.bm25 import BM25Retriever, tokenize_for_bm25
from src.retrieval.hybrid import reciprocal_rank_fusion
from src.retrieval.rag_pipeline import RAGPipeline
from src.retrieval.validator import detect_abstention, parse_citations, validate_contract


SAMPLE_CHUNKS: list[dict[str, Any]] = [
    {
        "chunk_id": "arXiv:2412.20185#chunk_1",
        "doc_id": "arXiv:2412.20185",
        "chunk_index": 1,
        "year": 2024,
        "primary_category": "cs.LG",
        "title": "DecDEC Low-Bit Quantization",
        "url": "https://arxiv.org/abs/2412.20185",
        "text": "DecDEC reduces perplexity of 3-bit Llama-3-8B from 10.15 to 9.12 on NVIDIA RTX 4050.",
    },
    {
        "chunk_id": "arXiv:2501.00365#chunk_0",
        "doc_id": "arXiv:2501.00365",
        "chunk_index": 0,
        "year": 2024,
        "primary_category": "cs.LG",
        "title": "Low-Rank Adaptation Review",
        "url": "https://arxiv.org/abs/2501.00365",
        "text": "Low-Rank Adaptation (LoRA) provides parameter-efficient fine-tuning for foundation models.",
    },
    {
        "chunk_id": "arXiv:2512.07450#chunk_0",
        "doc_id": "arXiv:2512.07450",
        "chunk_index": 0,
        "year": 2025,
        "primary_category": "cs.LG",
        "title": "Forget and Explain GNN Unlearning",
        "url": "https://arxiv.org/abs/2512.07450",
        "text": "Explainability-driven verifier checks GNN unlearning under GDPR using five metrics.",
    },
]


class _FakeHybridRetriever:
    def search(self, query: str, top_k: int = 5, mode: str = "hybrid") -> list[dict[str, Any]]:
        return [dict(c, rank=i, score=0.03) for i, c in enumerate(SAMPLE_CHUNKS[:top_k], start=1)]

    def close(self) -> None:
        pass


class _ScriptedGenerator:
    model_name = "mock-llama3.2:3b"

    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.calls = 0

    def generate(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        retry_feedback: str | None = None,
        previous_answer: str | None = None,
    ) -> str:
        idx = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[idx]


class TestRetrievalAndContract(unittest.TestCase):
    def test_bm25_tokenizer_preserves_compounds_and_subtokens(self) -> None:
        toks = tokenize_for_bm25("DecDEC improves 3-bit Llama-3-8B quantization.")
        self.assertIn("decdec", toks)
        self.assertIn("3-bit", toks)
        self.assertIn("bit", toks)
        self.assertIn("llama-3-8b", toks)
        self.assertIn("llama", toks)

    def test_bm25_retriever_ranks_exact_term_first(self) -> None:
        bm25 = BM25Retriever(SAMPLE_CHUNKS)
        hits = bm25.search("DecDEC 3-bit Llama-3-8B perplexity", top_k=2)
        self.assertEqual(len(hits), 2)
        self.assertEqual(hits[0]["chunk_id"], "arXiv:2412.20185#chunk_1")
        self.assertGreater(hits[0]["score"], hits[1]["score"])

    def test_rrf_formula_k60(self) -> None:
        dense = [
            dict(SAMPLE_CHUNKS[0], rank=1, score=0.8, method="dense"),
            dict(SAMPLE_CHUNKS[1], rank=2, score=0.7, method="dense"),
        ]
        bm25 = [
            dict(SAMPLE_CHUNKS[1], rank=1, score=12.0, method="bm25"),
            dict(SAMPLE_CHUNKS[2], rank=2, score=8.0, method="bm25"),
        ]
        fused = reciprocal_rank_fusion([dense, bm25], k=60, top_k=3)
        # chunk 1 appears at rank 2 (dense) and rank 1 (bm25) -> highest RRF score!
        self.assertEqual(fused[0]["chunk_id"], "arXiv:2501.00365#chunk_0")
        expected = round(1.0 / (60 + 2) + 1.0 / (60 + 1), 6)
        self.assertAlmostEqual(fused[0]["rrf_score"], expected, places=6)
        self.assertEqual(fused[0]["dense_rank"], 2)
        self.assertEqual(fused[0]["bm25_rank"], 1)

    def test_parse_and_validate_citations_valid_and_hallucinated(self) -> None:
        ok = validate_contract("DecDEC reduces perplexity to 9.12 [1], while LoRA adapts models [2].", SAMPLE_CHUNKS)
        self.assertTrue(ok.is_valid)
        self.assertEqual(ok.status, "answered")
        self.assertEqual(ok.cited_indices, [1, 2])
        self.assertEqual(ok.cited_chunk_ids, ["arXiv:2412.20185#chunk_1", "arXiv:2501.00365#chunk_0"])

        bad = validate_contract("According to [1] and [9], accuracy improves.", SAMPLE_CHUNKS)
        self.assertFalse(bad.is_valid)
        self.assertEqual(bad.invalid_citations, ["[9]"])

        no_cite = validate_contract("DecDEC reduces perplexity to 9.12 without any citations.", SAMPLE_CHUNKS)
        self.assertFalse(no_cite.is_valid)

    def test_abstention_detection(self) -> None:
        resp = "INSUFFICIENT_CONTEXT: The provided corpus does not contain sufficient information to answer this question."
        self.assertTrue(detect_abstention(resp))
        val = validate_contract(resp, SAMPLE_CHUNKS)
        self.assertTrue(val.is_valid)
        self.assertEqual(val.status, "abstained")

    def test_rag_pipeline_retries_once_and_recovers(self) -> None:
        gen = _ScriptedGenerator(
            [
                "DecDEC lowers perplexity to 9.12 [9].",  # invalid citation on attempt 1
                "DecDEC reduces 3-bit Llama-3-8B perplexity from 10.15 to 9.12 [1].",  # valid on attempt 2
            ]
        )
        pipe = RAGPipeline(retriever=_FakeHybridRetriever(), generator=gen, top_k=3, max_retries=1)  # type: ignore[arg-type]
        res = pipe.answer("What does DecDEC achieve?")
        self.assertTrue(res["contract_valid"])
        self.assertEqual(res["status"], "answered")
        self.assertEqual(res["attempts"], 2)
        self.assertEqual(res["cited_chunk_ids"], ["arXiv:2412.20185#chunk_1"])

    def test_rag_pipeline_falls_back_to_uncertain_after_double_violation(self) -> None:
        gen = _ScriptedGenerator(
            [
                "Unverified claim without citations.",
                "Still hallucinating source [8].",
            ]
        )
        pipe = RAGPipeline(retriever=_FakeHybridRetriever(), generator=gen, top_k=3, max_retries=1)  # type: ignore[arg-type]
        res = pipe.answer("What does DecDEC achieve?")
        self.assertFalse(res["contract_valid"])
        self.assertEqual(res["status"], "uncertain")
        self.assertEqual(res["attempts"], 2)
        self.assertIn("UNCERTAIN_RESPONSE", res["answer"])


if __name__ == "__main__":
    unittest.main()
