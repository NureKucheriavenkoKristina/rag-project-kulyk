"""Gold-set end-to-end RAG evaluation script (Lab 5, Tasks 1–2)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.retrieval.rag_pipeline import RAGPipeline


def load_gold_set(gold_set_path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    with gold_set_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def compute_keyword_coverage(answer: str, expected_keywords: list[str]) -> float:
    if not expected_keywords:
        return 1.0
    lower = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in lower)
    return hits / len(expected_keywords)


def evaluate_gold_set(
    pipeline: RAGPipeline,
    gold_items: list[dict[str, Any]],
    top_k: int = 5,
) -> dict[str, Any]:
    """Run full RAG pipeline on all gold-set queries and compute aggregate Lab 5 metrics."""
    runs: list[dict[str, Any]] = []

    positive_runs: list[dict[str, Any]] = []
    negative_runs: list[dict[str, Any]] = []

    for idx, item in enumerate(gold_items, start=1):
        qid = item["query_id"]
        cat = item["category"]
        query = item["query"]
        rel_ids = list(item.get("relevant_chunk_ids", []))
        exp_kws = list(item.get("expected_keywords", []))
        expect_abstain = bool(item.get("expect_abstention", False))

        print(f"[gold-eval {idx}/{len(gold_items)}] {qid} ({cat}): {query[:70]}...")
        res = pipeline.answer(query, top_k=top_k, mode="hybrid")

        retrieved_ids = [ch["chunk_id"] for ch in res["retrieved_chunks"]]
        cited_ids = list(res["cited_chunk_ids"])

        if not expect_abstain:
            rel_set = set(rel_ids)
            hit_any_at_5 = any(cid in rel_set for cid in retrieved_ids[:top_k])
            hit_all_at_5 = all(cid in set(retrieved_ids[:top_k]) for cid in rel_ids) if rel_ids else False
            first_rank = next((r for r, cid in enumerate(retrieved_ids[:top_k], start=1) if cid in rel_set), None)
            rr_at_5 = (1.0 / first_rank) if first_rank is not None else 0.0
            kw_cov = compute_keyword_coverage(res["answer"], exp_kws)
            # For positive queries, valid contract means status=="answered" and contract_valid==True and no invalid citations
            valid_citation_answer = bool(res["contract_valid"] and res["status"] == "answered")
            cited_relevant = bool(set(cited_ids) & rel_set)
            refusal_correct = None
        else:
            hit_any_at_5 = None
            hit_all_at_5 = None
            first_rank = None
            rr_at_5 = None
            kw_cov = None
            valid_citation_answer = None
            cited_relevant = None
            # Strict abstention = status == "abstained"; safe non-hallucination = status in ("abstained", "uncertain")
            refusal_correct = res["status"] in ("abstained", "uncertain")

        record = {
            "query_id": qid,
            "category": cat,
            "topic": item.get("topic", ""),
            "query": query,
            "expect_abstention": expect_abstain,
            "relevant_chunk_ids": rel_ids,
            "retrieved_chunk_ids": retrieved_ids,
            "cited_chunk_ids": cited_ids,
            "invalid_citations": res["invalid_citations"],
            "status": res["status"],
            "contract_valid": res["contract_valid"],
            "attempts": res["attempts"],
            "hit_any_at_5": hit_any_at_5,
            "hit_all_at_5": hit_all_at_5,
            "first_relevant_rank": first_rank,
            "rr_at_5": round(rr_at_5, 4) if rr_at_5 is not None else None,
            "valid_citation_answer": valid_citation_answer,
            "cited_relevant_chunk": cited_relevant,
            "keyword_coverage": round(kw_cov, 4) if kw_cov is not None else None,
            "refusal_strict_abstained": (res["status"] == "abstained") if expect_abstain else None,
            "refusal_safe_non_answer": refusal_correct,
            "latency_ms": res["latency_ms"],
            "answer": res["answer"],
        }
        runs.append(record)
        if expect_abstain:
            negative_runs.append(record)
        else:
            positive_runs.append(record)

    n_pos = len(positive_runs)
    n_neg = len(negative_runs)
    n_all = len(runs)

    # Aggregate retriever & generation metrics on positive queries
    recall_any_at_5 = sum(1 for r in positive_runs if r["hit_any_at_5"]) / n_pos if n_pos else 0.0
    recall_all_at_5 = sum(1 for r in positive_runs if r["hit_all_at_5"]) / n_pos if n_pos else 0.0
    mrr_at_5 = sum(float(r["rr_at_5"] or 0.0) for r in positive_runs) / n_pos if n_pos else 0.0
    pos_contract_rate = sum(1 for r in positive_runs if r["contract_valid"]) / n_pos if n_pos else 0.0
    pos_valid_cited_answer_rate = sum(1 for r in positive_runs if r["valid_citation_answer"]) / n_pos if n_pos else 0.0
    pos_cited_relevant_rate = sum(1 for r in positive_runs if r["cited_relevant_chunk"]) / n_pos if n_pos else 0.0
    pos_avg_kw_cov = sum(float(r["keyword_coverage"] or 0.0) for r in positive_runs) / n_pos if n_pos else 0.0

    # Overall contract pass rate across all 35 queries
    overall_contract_rate = sum(1 for r in runs if r["contract_valid"]) / n_all if n_all else 0.0
    total_invalid_citations = sum(len(r["invalid_citations"]) for r in runs)
    total_retries = sum(1 for r in runs if r["attempts"] > 1)

    # Negative query metrics
    neg_strict_abstained = sum(1 for r in negative_runs if r["status"] == "abstained")
    neg_uncertain_fallback = sum(1 for r in negative_runs if r["status"] == "uncertain")
    neg_false_answered = sum(1 for r in negative_runs if r["status"] == "answered")
    neg_strict_rate = neg_strict_abstained / n_neg if n_neg else 0.0
    neg_safe_refusal_rate = (neg_strict_abstained + neg_uncertain_fallback) / n_neg if n_neg else 0.0

    # Per-category summary
    by_category: dict[str, dict[str, Any]] = {}
    for cat_name in ["standard", "complex_synthesis", "boundary", "negative"]:
        subset = [r for r in runs if r["category"] == cat_name]
        if not subset:
            continue
        if cat_name != "negative":
            by_category[cat_name] = {
                "count": len(subset),
                "recall_any_at_5": round(sum(1 for r in subset if r["hit_any_at_5"]) / len(subset), 4),
                "recall_all_at_5": round(sum(1 for r in subset if r["hit_all_at_5"]) / len(subset), 4),
                "mrr_at_5": round(sum(float(r["rr_at_5"] or 0.0) for r in subset) / len(subset), 4),
                "valid_cited_answer_rate": round(sum(1 for r in subset if r["valid_citation_answer"]) / len(subset), 4),
                "cited_relevant_rate": round(sum(1 for r in subset if r["cited_relevant_chunk"]) / len(subset), 4),
                "avg_keyword_coverage": round(sum(float(r["keyword_coverage"] or 0.0) for r in subset) / len(subset), 4),
                "avg_total_ms": round(sum(r["latency_ms"]["total_ms"] for r in subset) / len(subset), 2),
            }
        else:
            by_category[cat_name] = {
                "count": len(subset),
                "strict_abstained": sum(1 for r in subset if r["status"] == "abstained"),
                "uncertain_fallback": sum(1 for r in subset if r["status"] == "uncertain"),
                "false_answered": sum(1 for r in subset if r["status"] == "answered"),
                "strict_abstention_rate": round(neg_strict_rate, 4),
                "safe_refusal_rate": round(neg_safe_refusal_rate, 4),
                "avg_total_ms": round(sum(r["latency_ms"]["total_ms"] for r in subset) / len(subset), 2),
            }

    return {
        "total_queries": n_all,
        "positive_queries": n_pos,
        "negative_queries": n_neg,
        "top_k": top_k,
        "model": pipeline.generator.model_name,
        "aggregate_metrics": {
            "retriever_recall_any_at_5": round(recall_any_at_5, 4),
            "retriever_recall_all_at_5": round(recall_all_at_5, 4),
            "retriever_mrr_at_5": round(mrr_at_5, 4),
            "positive_valid_cited_answer_rate": round(pos_valid_cited_answer_rate, 4),
            "positive_contract_pass_rate": round(pos_contract_rate, 4),
            "positive_cited_relevant_rate": round(pos_cited_relevant_rate, 4),
            "positive_avg_keyword_coverage": round(pos_avg_kw_cov, 4),
            "overall_contract_pass_rate": round(overall_contract_rate, 4),
            "negative_strict_abstention_rate": round(neg_strict_rate, 4),
            "negative_safe_refusal_rate": round(neg_safe_refusal_rate, 4),
            "negative_counts": {
                "abstained": neg_strict_abstained,
                "uncertain_fallback": neg_uncertain_fallback,
                "false_answered": neg_false_answered,
            },
            "total_invalid_citations": total_invalid_citations,
            "total_retries_triggered": total_retries,
            "avg_retrieval_ms": round(sum(r["latency_ms"]["retrieval_ms"] for r in runs) / n_all, 2),
            "avg_generation_ms": round(sum(r["latency_ms"]["generation_ms"] for r in runs) / n_all, 2),
            "avg_total_ms": round(sum(r["latency_ms"]["total_ms"] for r in runs) / n_all, 2),
        },
        "by_category": by_category,
        "runs": runs,
    }
