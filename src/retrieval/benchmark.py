"""Benchmarks comparing Dense, BM25, and Hybrid RRF plus 7 end-to-end RAG demonstrations (Lab 4)."""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.embeddings.evaluate import compute_retrieval_metrics, load_eval_set
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.rag_pipeline import RAGPipeline

# 5 comparative queries contrasting exact-term (BM25-friendly) vs paraphrased (Dense-friendly)
COMPARISON_QUERIES: list[dict[str, str]] = [
    {
        "id": "c1",
        "type": "exact_term",
        "query": "DecDEC 3-bit Llama-3-8B-Instruct perplexity RTX 4050",
    },
    {
        "id": "c2",
        "type": "exact_term",
        "query": "NetFlowGen DDoS attack detection NetFlow records",
    },
    {
        "id": "c3",
        "type": "exact_term",
        "query": "SVH-PSL Stein Variational Gradient Descent Hypernetworks Pareto",
    },
    {
        "id": "c4",
        "type": "paraphrased",
        "query": "How can small adapter weights lower GPU memory when specializing huge neural networks?",
    },
    {
        "id": "c5",
        "type": "paraphrased",
        "query": "How can we prove that a graph model truly erased private user records after deletion?",
    },
]

# 7 end-to-end RAG demonstration queries (5 factual/technical + 1 synthesis + 1 off-topic abstention)
END2END_DEMO_QUERIES: list[dict[str, str]] = [
    {
        "id": "rag_1",
        "category": "exact_term_metrics",
        "query": "What inference perplexity improvement does DecDEC achieve for 3-bit Llama-3-8B quantization?",
    },
    {
        "id": "rag_2",
        "category": "paraphrased_concept",
        "query": "How can explainability metrics verify whether graph neural network unlearning actually erased targeted data under GDPR?",
    },
    {
        "id": "rag_3",
        "category": "method_overview",
        "query": "How does HGMEM hypergraph-based working memory improve multi-step RAG for long-context reasoning?",
    },
    {
        "id": "rag_4",
        "category": "domain_application",
        "query": "How does a hybrid physics and Gaussian process regression model quantify uncertainty for forward osmosis water flux?",
    },
    {
        "id": "rag_5",
        "category": "concise_fact",
        "query": "How does prompt repetition affect accuracy and latency in non-reasoning large language models?",
    },
    {
        "id": "rag_6",
        "category": "multi_paper_synthesis",
        "query": "Which methods in the corpus address parameter-efficient fine-tuning or catastrophic forgetting in LoRA?",
    },
    {
        "id": "rag_7",
        "category": "negative_out_of_domain",
        "query": "What is the official traditional recipe for making pistachio ice cream at home?",
    },
]


def compare_retrievers(
    hybrid_retriever: HybridRetriever,
    eval_set_path: Path,
    top_k: int = 5,
) -> dict[str, Any]:
    """Benchmark Dense vs BM25 vs Hybrid (RRF k=60) on eval-set.jsonl and 5 example queries."""
    eval_pairs = load_eval_set(eval_set_path)

    eval_summary: dict[str, Any] = {}
    for mode in ("dense", "bm25", "hybrid"):
        ranks: list[int | None] = []
        doc_ranks: list[int | None] = []
        latencies_ms: list[float] = []

        # Warm-up
        hybrid_retriever.search(eval_pairs[0]["query"], top_k=10, mode=mode)

        for pair in eval_pairs:
            t0 = time.perf_counter()
            hits = hybrid_retriever.search(pair["query"], top_k=10, mode=mode)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            target_chunk = pair["relevant_chunk_id"]
            target_doc = pair["relevant_doc_id"]
            ranks.append(next((h["rank"] for h in hits if h["chunk_id"] == target_chunk), None))
            doc_ranks.append(next((h["rank"] for h in hits if h["doc_id"] == target_doc), None))

        eval_summary[mode] = {
            "chunk_level": compute_retrieval_metrics(ranks),
            "doc_level": compute_retrieval_metrics(doc_ranks),
            "avg_latency_ms": round(statistics.mean(latencies_ms), 2),
            "median_latency_ms": round(statistics.median(latencies_ms), 2),
        }
        cm = eval_summary[mode]["chunk_level"]
        print(
            f"[compare] {mode:6s} -> R@1={cm['recall_at_1']*100:5.1f}% "
            f"R@5={cm['recall_at_5']*100:5.1f}% R@10={cm['recall_at_10']*100:5.1f}% "
            f"MRR@10={cm['mrr_at_10']:.4f} lat={eval_summary[mode]['avg_latency_ms']:.2f}ms",
            flush=True,
        )

    examples: list[dict[str, Any]] = []
    for item in COMPARISON_QUERIES:
        q = item["query"]
        d_hits = hybrid_retriever.search_dense(q, top_k=top_k)
        b_hits = hybrid_retriever.search_bm25(q, top_k=top_k)
        h_hits = hybrid_retriever.search_hybrid(q, top_k=top_k)
        examples.append(
            {
                "id": item["id"],
                "type": item["type"],
                "query": q,
                "dense_top5": [
                    {"rank": h["rank"], "chunk_id": h["chunk_id"], "score": h["score"], "title": h["title"]}
                    for h in d_hits
                ],
                "bm25_top5": [
                    {"rank": h["rank"], "chunk_id": h["chunk_id"], "score": h["score"], "title": h["title"]}
                    for h in b_hits
                ],
                "hybrid_top5": [
                    {
                        "rank": h["rank"],
                        "chunk_id": h["chunk_id"],
                        "rrf_score": h["rrf_score"],
                        "dense_rank": h["dense_rank"],
                        "bm25_rank": h["bm25_rank"],
                        "title": h["title"],
                    }
                    for h in h_hits
                ],
            }
        )

    return {
        "eval_set_size": len(eval_pairs),
        "rrf_k": hybrid_retriever.rrf_k,
        "eval_metrics": eval_summary,
        "comparison_examples": examples,
    }


def run_end2end_demos(pipeline: RAGPipeline, top_k: int = 5) -> dict[str, Any]:
    """Execute 7 end-to-end RAG queries (retrieval + Ollama + contract validation)."""
    runs: list[dict[str, Any]] = []
    for item in END2END_DEMO_QUERIES:
        print(f"[rag-demo] Running {item['id']} ({item['category']}): {item['query']}", flush=True)
        res = pipeline.answer(item["query"], top_k=top_k, mode="hybrid")
        res["demo_id"] = item["id"]
        res["category"] = item["category"]
        runs.append(res)
        print(
            f"  -> status={res['status']} valid={res['contract_valid']} "
            f"attempts={res['attempts']} cites={res['cited_chunk_ids']} "
            f"total={res['latency_ms']['total_ms']:.0f}ms",
            flush=True,
        )

    valid_rate = sum(1 for r in runs if r["contract_valid"]) / max(1, len(runs))
    avg_ret = statistics.mean(r["latency_ms"]["retrieval_ms"] for r in runs)
    avg_gen = statistics.mean(r["latency_ms"]["generation_ms"] for r in runs)
    avg_tot = statistics.mean(r["latency_ms"]["total_ms"] for r in runs)

    return {
        "model": pipeline.generator.model_name,
        "top_k": top_k,
        "num_queries": len(runs),
        "contract_pass_rate": round(valid_rate, 4),
        "avg_retrieval_ms": round(avg_ret, 2),
        "avg_generation_ms": round(avg_gen, 2),
        "avg_total_ms": round(avg_tot, 2),
        "runs": runs,
    }


def generate_lab4_charts(
    comp_data: dict[str, Any],
    rag_data: dict[str, Any],
    figures_dir: Path,
) -> list[Path]:
    """Generate Ukrainian matplotlib figures for the Lab 4 report."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#444444",
            "axes.linewidth": 0.8,
            "grid.alpha": 0.3,
        }
    )
    generated: list[Path] = []

    # Figure 1: Dense vs BM25 vs Hybrid RRF quality & latency
    em = comp_data["eval_metrics"]
    modes = ["dense", "bm25", "hybrid"]
    mode_labels = ["Щільний\n(ChromaDB)", "Розріджений\n(BM25)", "Гібридний\n(RRF k=60)"]

    r1 = [em[m]["chunk_level"]["recall_at_1"] * 100 for m in modes]
    r5 = [em[m]["chunk_level"]["recall_at_5"] * 100 for m in modes]
    r10 = [em[m]["chunk_level"]["recall_at_10"] * 100 for m in modes]
    mrr = [em[m]["chunk_level"]["mrr_at_10"] * 100 for m in modes]
    lats = [em[m]["avg_latency_ms"] for m in modes]

    x = np.arange(len(modes))
    w = 0.19
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=220, gridspec_kw={"width_ratios": [1.45, 1.0]})

    bars_list = [
        ax1.bar(x - 1.5 * w, r1, width=w, color="#4C51BF", label="Recall@1 (%)"),
        ax1.bar(x - 0.5 * w, r5, width=w, color="#2B6CB0", label="Recall@5 (%)"),
        ax1.bar(x + 0.5 * w, r10, width=w, color="#2F855A", label="Recall@10 (%)"),
        ax1.bar(x + 1.5 * w, mrr, width=w, color="#D69E2E", label="MRR@10 (%)"),
    ]
    for bars in bars_list:
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5)

    ax1.set_ylim(0, 115)
    ax1.set_xticks(x)
    ax1.set_xticklabels(mode_labels, fontsize=9.5)
    ax1.set_ylabel("Значення метрики (%)", fontsize=10)
    ax1.set_title("Якість пошуку (eval-set.jsonl, 20 запитів)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, axis="y")
    ax1.legend(fontsize=8.2, loc="lower right", frameon=True)

    b_lat = ax2.bar(mode_labels, lats, color=["#2B6CB0", "#38A169", "#805AD5"], width=0.52)
    max_l = max(lats) if lats else 1.0
    for b, v in zip(b_lat, lats):
        ax2.text(b.get_x() + b.get_width() / 2, v + max_l * 0.03, f"{v:.1f} мс", ha="center", va="bottom", fontsize=9, fontweight="bold")
    ax2.set_ylim(0, max_l * 1.22)
    ax2.set_ylabel("Середня затримка пошуку (мс)", fontsize=10)
    ax2.set_title("Швидкодія ретриверів (top-10)", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y")

    fig.suptitle("Порівняння щільного (ChromaDB), розрідженого (BM25) та гібридного (RRF) пошуку", fontsize=11.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    p1 = figures_dir / "retriever_comparison.png"
    fig.savefig(p1, dpi=220, bbox_inches="tight")
    plt.close(fig)
    generated.append(p1)

    # Figure 2: End-to-end RAG latency breakdown & contract status on 7 queries
    runs = rag_data["runs"]
    q_labels = [f"{r['demo_id']}\n({r['status']})" for r in runs]
    ret_s = [r["latency_ms"]["retrieval_ms"] / 1000.0 for r in runs]
    gen_s = [r["latency_ms"]["generation_ms"] / 1000.0 for r in runs]
    cites_cnt = [len(r["cited_chunk_ids"]) for r in runs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=220, gridspec_kw={"width_ratios": [1.35, 1.0]})
    x2 = np.arange(len(runs))
    ax1.bar(x2, ret_s, color="#2B6CB0", width=0.58, label="Гібридний пошук (RRF)")
    ax1.bar(x2, gen_s, bottom=ret_s, color="#DD6B20", width=0.58, label=f"Генерація Ollama ({rag_data['model']})")
    tot_s = [a + b for a, b in zip(ret_s, gen_s)]
    max_t = max(tot_s) if tot_s else 1.0
    for i, t in enumerate(tot_s):
        ax1.text(i, t + max_t * 0.025, f"{t:.2f} с", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax1.set_ylim(0, max_t * 1.18)
    ax1.set_xticks(x2)
    ax1.set_xticklabels(q_labels, fontsize=8.0)
    ax1.set_ylabel("Час виконання (секунди)", fontsize=10)
    ax1.set_title("Час наскрізної відповіді RAG (пошук + генерація)", fontsize=10.5, fontweight="bold")
    ax1.grid(True, axis="y")
    ax1.legend(fontsize=8.5, frameon=True)

    bar_colors = [
        "#2F855A" if r["status"] == "answered" else ("#3182CE" if r["status"] == "abstained" else "#C53030")
        for r in runs
    ]
    b_c = ax2.bar([r["demo_id"] for r in runs], cites_cnt, color=bar_colors, width=0.55)
    for b, r in zip(b_c, runs):
        lbl = f"{len(r['cited_chunk_ids'])}" if r["status"] == "answered" else ("відмова" if r["status"] == "abstained" else "невпевн.")
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.12, lbl, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylim(0, max(cites_cnt + [3]) + 1.2)
    ax2.set_ylabel("Кількість валідних цитованих чанків", fontsize=10)
    ax2.set_title("Контракт цитування та відмова на позакорпусному запиті", fontsize=10.0, fontweight="bold")
    ax2.grid(True, axis="y")

    fig.suptitle(
        f"Наскрізне тестування RAG-системи ({rag_data['num_queries']} запитів, "
        f"валідність контракту = {rag_data['contract_pass_rate']*100:.0f}%)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    p2 = figures_dir / "rag_end2end_summary.png"
    fig.savefig(p2, dpi=220, bbox_inches="tight")
    plt.close(fig)
    generated.append(p2)

    print(f"[charts] Generated {len(generated)} Lab 4 figures in {figures_dir}", flush=True)
    return generated
