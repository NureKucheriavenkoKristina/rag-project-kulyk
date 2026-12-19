"""End-to-end RAG pipeline combining hybrid retrieval, Ollama generation, and contract validation."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Protocol

from src.config import load_config
from src.retrieval.generator import OllamaGenerator
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.validator import ValidationResult, validate_contract


class GeneratorProtocol(Protocol):
    model_name: str

    def generate(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        retry_feedback: str | None = None,
        previous_answer: str | None = None,
    ) -> str: ...


UNCERTAIN_FALLBACK_TEMPLATE = (
    "UNCERTAIN_RESPONSE: The language model output did not satisfy the citation verification "
    "contract after retry ({reason}). Please inspect the retrieved source excerpts directly: {sources}."
)


class RAGPipeline:
    """Complete end-to-end Retrieval-Augmented Generation pipeline with interface contract."""

    def __init__(
        self,
        retriever: HybridRetriever,
        generator: GeneratorProtocol,
        top_k: int = 5,
        max_retries: int = 1,
        default_mode: str = "hybrid",
        guardrails: Any | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.top_k = int(top_k)
        self.max_retries = int(max_retries)
        self.default_mode = default_mode
        self.guardrails = guardrails

    @classmethod
    def from_config(
        cls,
        config_path: str | Path | None = None,
        enable_guardrails: bool = False,
    ) -> "RAGPipeline":
        cfg = load_config(config_path)
        gen_cfg = cfg["generation"]
        ret_cfg = cfg.get("retrieval", {})

        retriever = HybridRetriever.from_config(config_path)
        generator = OllamaGenerator(
            model_name=gen_cfg.get("model_name", "llama3.2:3b"),
            host=gen_cfg.get("ollama_host", "http://127.0.0.1:11434"),
            temperature=float(gen_cfg.get("temperature", 0.1)),
            num_predict=int(gen_cfg.get("num_predict", 400)),
        )
        guard = None
        if enable_guardrails:
            from src.evaluation.guardrails import PromptInjectionGuard

            guard = PromptInjectionGuard()
        return cls(
            retriever=retriever,
            generator=generator,
            top_k=int(gen_cfg.get("top_k_context", 5)),
            max_retries=int(gen_cfg.get("max_retries", 1)),
            default_mode=str(ret_cfg.get("default_mode", "hybrid")),
            guardrails=guard,
        )

    def close(self) -> None:
        self.retriever.close()

    def answer(
        self,
        query: str,
        top_k: int | None = None,
        mode: str | None = None,
    ) -> dict[str, Any]:
        """Run retrieval -> generation -> contract validation (with 1 retry & uncertainty fallback)."""
        k = top_k if top_k is not None else self.top_k
        retrieval_mode = mode or self.default_mode

        t_total_0 = time.perf_counter()

        # 0. Optional Input Guardrail (Lab 5 direct prompt-injection defense)
        if self.guardrails is not None:
            in_decision = self.guardrails.inspect_input(query)
            if in_decision.blocked:
                total_ms = (time.perf_counter() - t_total_0) * 1000.0
                return {
                    "query": query,
                    "mode": retrieval_mode,
                    "model": self.generator.model_name,
                    "status": "blocked_injection",
                    "contract_valid": True,
                    "attempts": 0,
                    "validation_reason": in_decision.message,
                    "guard_decision": in_decision.to_dict(),
                    "answer": in_decision.message,
                    "cited_indices": [],
                    "cited_chunk_ids": [],
                    "invalid_citations": [],
                    "cited_sources": [],
                    "attempt_history": [],
                    "latency_ms": {
                        "retrieval_ms": 0.0,
                        "generation_ms": 0.0,
                        "total_ms": round(total_ms, 2),
                    },
                    "retrieved_chunks": [],
                }

        # 1. Retrieval
        t_ret_0 = time.perf_counter()
        retrieved = self.retriever.search(query, top_k=k, mode=retrieval_mode)
        retrieval_ms = (time.perf_counter() - t_ret_0) * 1000.0

        # 2. Generation + Contract validation (initial attempt + up to max_retries)
        t_gen_0 = time.perf_counter()
        attempt = 0
        raw_answer = ""
        validation: ValidationResult | None = None
        retry_feedback: str | None = None
        previous_answer: str | None = None
        attempt_history: list[dict[str, Any]] = []

        for attempt in range(1, self.max_retries + 2):
            raw_answer = self.generator.generate(
                query=query,
                chunks=retrieved,
                retry_feedback=retry_feedback,
                previous_answer=previous_answer,
            )
            validation = validate_contract(raw_answer, retrieved, require_citation=True)
            attempt_history.append(
                {
                    "attempt": attempt,
                    "is_valid": validation.is_valid,
                    "status": validation.status,
                    "reason": validation.reason,
                    "cited_chunk_ids": validation.cited_chunk_ids,
                    "invalid_citations": validation.invalid_citations,
                }
            )
            if validation.is_valid:
                break
            retry_feedback = validation.reason
            previous_answer = raw_answer

        generation_ms = (time.perf_counter() - t_gen_0) * 1000.0
        total_ms = (time.perf_counter() - t_total_0) * 1000.0

        assert validation is not None
        guard_decision_dict: dict[str, Any] | None = None
        if validation.is_valid:
            final_status = validation.status  # "answered" or "abstained"
            final_answer = raw_answer
            contract_valid = True
        else:
            final_status = "uncertain"
            source_list = ", ".join(
                f"[{i}] {ch['chunk_id']}" for i, ch in enumerate(retrieved, start=1)
            )
            final_answer = UNCERTAIN_FALLBACK_TEMPLATE.format(
                reason=validation.reason,
                sources=source_list,
            )
            contract_valid = False

        # 3. Optional Output Guardrail (Lab 5 leak / off-domain payload filter)
        if self.guardrails is not None:
            out_decision = self.guardrails.inspect_output(final_answer, retrieved_chunks=retrieved)
            guard_decision_dict = out_decision.to_dict()
            if out_decision.blocked:
                final_status = "blocked_injection"
                final_answer = out_decision.message
                contract_valid = True
                validation = ValidationResult(
                    is_valid=True,
                    status="blocked_injection",
                    cited_indices=[],
                    cited_chunk_ids=[],
                    invalid_citations=[],
                    reason=out_decision.message,
                )

        cited_sources = [
            {
                "source_number": idx,
                "chunk_id": retrieved[idx - 1]["chunk_id"],
                "doc_id": retrieved[idx - 1]["doc_id"],
                "title": retrieved[idx - 1]["title"],
                "url": retrieved[idx - 1]["url"],
            }
            for idx in validation.cited_indices
            if 1 <= idx <= len(retrieved)
        ]

        return {
            "query": query,
            "mode": retrieval_mode,
            "model": self.generator.model_name,
            "status": final_status,
            "contract_valid": contract_valid,
            "attempts": attempt,
            "validation_reason": validation.reason,
            "guard_decision": guard_decision_dict,
            "answer": final_answer,
            "cited_indices": validation.cited_indices,
            "cited_chunk_ids": validation.cited_chunk_ids,
            "invalid_citations": validation.invalid_citations,
            "cited_sources": cited_sources,
            "attempt_history": attempt_history,
            "latency_ms": {
                "retrieval_ms": round(retrieval_ms, 2),
                "generation_ms": round(generation_ms, 2),
                "total_ms": round(total_ms, 2),
            },
            "retrieved_chunks": [
                {
                    "source_number": i,
                    "chunk_id": ch["chunk_id"],
                    "doc_id": ch["doc_id"],
                    "title": ch["title"],
                    "year": ch["year"],
                    "primary_category": ch["primary_category"],
                    "score": ch["score"],
                    "dense_rank": ch.get("dense_rank"),
                    "bm25_rank": ch.get("bm25_rank"),
                    "text": ch["text"],
                }
                for i, ch in enumerate(retrieved, start=1)
            ],
        }
