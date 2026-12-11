"""Evaluation of dense vector search (Recall@k, MRR@10) and HNSW parameter tuning (Lab 3, Task 5)."""

from __future__ import annotations

import json
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.embeddings.encoder import EmbeddingEncoder
from src.embeddings.index import DenseRetriever, build_chroma_index, load_chunks_jsonl

DEMO_QUERIES: list[str] = [
    "How does low-rank adaptation reduce the computational cost of adapting billion-parameter foundation models?",
    "What inference perplexity improvement does DecDEC achieve for 3-bit Llama-3-8B quantization on mobile GPUs?",
    "How can explainability metrics verify whether graph neural network unlearning actually erased targeted data under GDPR?",
    "How can Gaussian processes detect out-of-distribution inputs without OOD training samples?",
    "How does hypergraph-based working memory enhance multi-step RAG for long-context relational reasoning?",
]

HNSW_EXPERIMENT_GRID: list[dict[str, Any]] = [
    {"label": "cos | M=8, ef_c=40, ef_s=10", "space": "cosine", "m": 8, "ef_c": 40, "ef_s": 10},
    {"label": "cos | M=16, ef_c=100, ef_s=10", "space": "cosine", "m": 16, "ef_c": 100, "ef_s": 10},
    {"label": "cos | M=16, ef_c=100, ef_s=50", "space": "cosine", "m": 16, "ef_c": 100, "ef_s": 50},
    {"label": "cos | M=16, ef_c=200, ef_s=100", "space": "cosine", "m": 16, "ef_c": 200, "ef_s": 100},
    {"label": "cos | M=32, ef_c=200, ef_s=200", "space": "cosine", "m": 32, "ef_c": 200, "ef_s": 200},
    {"label": "l2  | M=16, ef_c=100, ef_s=50", "space": "l2", "m": 16, "ef_c": 100, "ef_s": 50},
    {"label": "ip  | M=16, ef_c=100, ef_s=50", "space": "ip", "m": 16, "ef_c": 100, "ef_s": 50},
]


def load_eval_set(eval_set_path: Path) -> list[dict[str, Any]]:
    """Load manually curated query -> relevant_chunk_id pairs from JSONL."""
    pairs: list[dict[str, Any]] = []
    with eval_set_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    return pairs


def compute_retrieval_metrics(
    ranks: list[int | None],
) -> dict[str, float]:
    """Compute Recall@1, Recall@5, Recall@10, and MRR@10 from a list of 1-based hit ranks."""
    n = len(ranks)
    if n == 0:
        return {"recall_at_1": 0.0, "recall_at_5": 0.0, "recall_at_10": 0.0, "mrr_at_10": 0.0}

    r1 = sum(1 for r in ranks if r is not None and r <= 1) / n
    r5 = sum(1 for r in ranks if r is not None and r <= 5) / n
    r10 = sum(1 for r in ranks if r is not None and r <= 10) / n
    mrr10 = sum((1.0 / r) for r in ranks if r is not None and r <= 10) / n

    return {
        "recall_at_1": round(r1, 4),
        "recall_at_5": round(r5, 4),
        "recall_at_10": round(r10, 4),
        "mrr_at_10": round(mrr10, 4),
    }


def evaluate_retriever(
    retriever: DenseRetriever,
    eval_pairs: list[dict[str, Any]],
    query_vectors: np.ndarray | None = None,
    max_k: int = 10,
) -> dict[str, Any]:
    """Evaluate a DenseRetriever against `eval_pairs` and return aggregate + per-query metrics."""
    ranks: list[int | None] = []
    doc_ranks: list[int | None] = []
    latencies_ms: list[float] = []
    per_query: list[dict[str, Any]] = []

    for idx, pair in enumerate(eval_pairs):
        t0 = time.perf_counter()
        if query_vectors is not None:
            hits = retriever.search_by_vector(query_vectors[idx].tolist(), top_k=max_k)
        else:
            hits = retriever.search(pair["query"], top_k=max_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        target_chunk = pair["relevant_chunk_id"]
        target_doc = pair["relevant_doc_id"]

        hit_rank = next((h["rank"] for h in hits if h["chunk_id"] == target_chunk), None)
        doc_rank = next((h["rank"] for h in hits if h["doc_id"] == target_doc), None)
        ranks.append(hit_rank)
        doc_ranks.append(doc_rank)

        top1 = hits[0] if hits else {}
        per_query.append(
            {
                "query_id": pair["query_id"],
                "topic": pair.get("topic", ""),
                "difficulty": pair.get("difficulty", ""),
                "query": pair["query"],
                "relevant_chunk_id": target_chunk,
                "chunk_rank": hit_rank,
                "doc_rank": doc_rank,
                "hit_at_5": hit_rank is not None and hit_rank <= 5,
                "hit_at_10": hit_rank is not None and hit_rank <= 10,
                "top1_chunk_id": top1.get("chunk_id", ""),
                "top1_similarity": top1.get("similarity", 0.0),
                "latency_ms": round(elapsed_ms, 2),
            }
        )

    chunk_metrics = compute_retrieval_metrics(ranks)
    doc_metrics = compute_retrieval_metrics(doc_ranks)

    return {
        "num_queries": len(eval_pairs),
        "chunk_level": chunk_metrics,
        "doc_level": doc_metrics,
        "avg_latency_ms": round(statistics.mean(latencies_ms), 2) if latencies_ms else 0.0,
        "median_latency_ms": round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0,
        "per_query": per_query,
    }


def run_hnsw_experiments(
    chunks: list[dict[str, Any]],
    corpus_embeddings: np.ndarray,
    eval_pairs: list[dict[str, Any]],
    encoder: EmbeddingEncoder,
    grid: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Benchmark multiple ChromaDB HNSW index configurations on the evaluation set."""
    configs = grid or HNSW_EXPERIMENT_GRID
    query_texts = [p["query"] for p in eval_pairs]
    query_vectors = encoder.encode_texts(query_texts, batch_size=32, show_progress_bar=False)

    results: list[dict[str, Any]] = []
    for cfg in configs:
        with tempfile.TemporaryDirectory(prefix="chroma_exp_", ignore_cleanup_errors=True) as tmp_dir:
            tmp_path = Path(tmp_dir)
            idx_stats = build_chroma_index(
                chunks=chunks,
                embeddings=corpus_embeddings,
                persist_directory=tmp_path,
                collection_name="exp_collection",
                space=cfg["space"],
                hnsw_m=cfg["m"],
                hnsw_construction_ef=cfg["ef_c"],
                hnsw_search_ef=cfg["ef_s"],
                recreate=True,
            )
            retriever = DenseRetriever(
                persist_directory=tmp_path,
                collection_name="exp_collection",
                encoder=encoder,
            )
            # Warm-up query to avoid first-call cold overhead in latency measurement
            retriever.search_by_vector(query_vectors[0].tolist(), top_k=10)
            eval_res = evaluate_retriever(retriever, eval_pairs, query_vectors=query_vectors, max_k=10)

            row = {
                "label": cfg["label"],
                "space": cfg["space"],
                "hnsw_m": cfg["m"],
                "hnsw_construction_ef": cfg["ef_c"],
                "hnsw_search_ef": cfg["ef_s"],
                "recall_at_1": eval_res["chunk_level"]["recall_at_1"],
                "recall_at_5": eval_res["chunk_level"]["recall_at_5"],
                "recall_at_10": eval_res["chunk_level"]["recall_at_10"],
                "mrr_at_10": eval_res["chunk_level"]["mrr_at_10"],
                "doc_recall_at_5": eval_res["doc_level"]["recall_at_5"],
                "doc_recall_at_10": eval_res["doc_level"]["recall_at_10"],
                "avg_latency_ms": eval_res["avg_latency_ms"],
                "index_build_seconds": idx_stats["index_build_seconds"],
                "disk_size_mb": idx_stats["disk_size_mb"],
            }
            results.append(row)
            print(
                f"[exp] {cfg['label']:32s} -> R@1={row['recall_at_1']:.2f} "
                f"R@5={row['recall_at_5']:.2f} R@10={row['recall_at_10']:.2f} "
                f"MRR@10={row['mrr_at_10']:.3f} lat={row['avg_latency_ms']:.2f}ms "
                f"disk={row['disk_size_mb']}MB",
                flush=True,
            )
            retriever.close()
            del retriever
    return results


def run_demo_queries(
    retriever: DenseRetriever,
    queries: list[str] | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Execute sample queries and collect formatted top-K outputs for the report."""
    q_list = queries or DEMO_QUERIES
    demos: list[dict[str, Any]] = []
    for i, q in enumerate(q_list, start=1):
        t0 = time.perf_counter()
        hits = retriever.search(q, top_k=top_k)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        demos.append(
            {
                "demo_no": i,
                "query": q,
                "latency_ms": elapsed_ms,
                "results": hits,
            }
        )
    return demos


def generate_lab3_charts(
    experiments: list[dict[str, Any]],
    main_eval: dict[str, Any],
    figures_dir: Path,
) -> list[Path]:
    """Generate Ukrainian matplotlib figures for the Lab 3 report."""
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

    # Chart 1: HNSW experiment comparison (Recall@5, Recall@10, MRR@10 + Latency)
    labels = [e["label"] for e in experiments]
    r5 = [e["recall_at_5"] * 100 for e in experiments]
    r10 = [e["recall_at_10"] * 100 for e in experiments]
    mrr = [e["mrr_at_10"] * 100 for e in experiments]
    lats = [e["avg_latency_ms"] for e in experiments]

    x = np.arange(len(labels))
    w = 0.27

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.9), dpi=220, gridspec_kw={"width_ratios": [1.5, 1.0]})
    b1 = ax1.bar(x - w, r5, width=w * 0.92, color="#2B6CB0", label="Recall@5 (%)")
    b2 = ax1.bar(x, r10, width=w * 0.92, color="#2F855A", label="Recall@10 (%)")
    b3 = ax1.bar(x + w, mrr, width=w * 0.92, color="#805AD5", label="MRR@10 (%)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 1.2,
                f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=0,
            )

    ax1.set_ylim(0, 112)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax1.set_ylabel("Значення метрики (%)", fontsize=9.5)
    ax1.set_title("Якість пошуку для різних конфігурацій HNSW", fontsize=10.5, fontweight="bold")
    ax1.grid(True, axis="y")
    ax1.legend(fontsize=8.2, loc="lower right", frameon=True)

    bars_lat = ax2.barh(labels[::-1], lats[::-1], color="#DD6B20", alpha=0.88, height=0.58)
    max_l = max(lats) if lats else 1.0
    for bar, val in zip(bars_lat, lats[::-1]):
        ax2.text(
            val + max_l * 0.025,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f} мс",
            va="center",
            ha="left",
            fontsize=8.2,
        )
    ax2.set_xlim(0, max_l * 1.28)
    ax2.set_xlabel("Середня затримка запиту (мс)", fontsize=9.5)
    ax2.set_title("Швидкодія пошуку (top-10)", fontsize=10.5, fontweight="bold")
    ax2.tick_params(axis="y", labelsize=8)
    ax2.grid(True, axis="x")

    fig.suptitle(
        "Порівняння параметрів векторного індексу ChromaDB HNSW (N = 7 035 чанків, 20 запитів)",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    p1 = figures_dir / "hnsw_experiments_comparison.png"
    fig.savefig(p1, dpi=220, bbox_inches="tight")
    plt.close(fig)
    generated.append(p1)

    # Chart 2: Rank distribution & Top-1 cosine similarity across the 20 eval queries
    pq = main_eval["per_query"]
    bucket_counts = {
        "Ранг 1\n(точне влучання)": sum(1 for r in pq if r["chunk_rank"] == 1),
        "Ранг 2–5\n(у Top-5)": sum(1 for r in pq if r["chunk_rank"] is not None and 2 <= r["chunk_rank"] <= 5),
        "Ранг 6–10\n(у Top-10)": sum(1 for r in pq if r["chunk_rank"] is not None and 6 <= r["chunk_rank"] <= 10),
        "Поза Top-10\n(промах)": sum(1 for r in pq if r["chunk_rank"] is None),
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), dpi=220)
    b_labels = list(bucket_counts.keys())
    b_vals = list(bucket_counts.values())
    b_colors = ["#2F855A", "#3182CE", "#D69E2E", "#C53030"]
    bars = ax1.bar(b_labels, b_vals, color=b_colors, width=0.55, edgecolor="white")
    for bar, val in zip(bars, b_vals):
        pct = 100.0 * val / max(1, len(pq))
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.35,
            f"{val} ({pct:.0f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax1.set_ylim(0, max(b_vals) + 3.2 if b_vals else 5)
    ax1.set_ylabel("Кількість запитів (з 20)", fontsize=10)
    ax1.set_title("Розподіл позиції релевантного чанка у видачі", fontsize=10.5, fontweight="bold")
    ax1.grid(True, axis="y")

    qids = [r["query_id"] for r in pq]
    sims = [r["top1_similarity"] for r in pq]
    sim_colors = ["#2F855A" if r["hit_at_5"] else ("#D69E2E" if r["hit_at_10"] else "#C53030") for r in pq]
    ax2.bar(qids, sims, color=sim_colors, edgecolor="white", width=0.68)
    ax2.axhline(
        statistics.mean(sims) if sims else 0.0,
        color="#2B6CB0",
        linestyle="--",
        linewidth=1.5,
        label=f"Середня подібність: {statistics.mean(sims):.3f}",
    )
    ax2.set_ylim(0, 1.05)
    ax2.set_xticks(range(len(qids)))
    ax2.set_xticklabels(qids, rotation=45, fontsize=8.2)
    ax2.set_ylabel("Косинусна подібність Top-1", fontsize=10)
    ax2.set_title("Оцінка подібності Top-1 за запитами (зелений = у Top-5)", fontsize=10.2, fontweight="bold")
    ax2.grid(True, axis="y")
    ax2.legend(fontsize=8.5, loc="lower right", frameon=True)

    fig.suptitle(
        f"Оцінювання векторного пошуку (Recall@5 = {main_eval['chunk_level']['recall_at_5']*100:.1f}%, "
        f"Recall@10 = {main_eval['chunk_level']['recall_at_10']*100:.1f}%, "
        f"MRR@10 = {main_eval['chunk_level']['mrr_at_10']:.3f})",
        fontsize=11.5,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    p2 = figures_dir / "eval_rank_distribution.png"
    fig.savefig(p2, dpi=220, bbox_inches="tight")
    plt.close(fig)
    generated.append(p2)

    print(f"[charts] Generated {len(generated)} Lab 3 figures in {figures_dir}", flush=True)
    return generated
