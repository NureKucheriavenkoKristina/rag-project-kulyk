"""Corpus statistics calculation and visualization charts for Lab 2 report & Data Card."""

from __future__ import annotations

import json
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Standard English stop-words for computing meaningful domain top-20 frequencies
STOP_WORDS: set[str] = {
    "a", "about", "above", "across", "after", "again", "against", "all", "almost",
    "alone", "along", "already", "also", "although", "always", "am", "among", "an",
    "and", "another", "any", "are", "around", "as", "at", "be", "because", "been",
    "before", "being", "below", "between", "both", "but", "by", "can", "cannot",
    "could", "did", "do", "does", "doing", "done", "down", "during", "each", "either",
    "enough", "even", "ever", "every", "few", "for", "from", "further", "get", "given",
    "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him",
    "himself", "his", "how", "however", "i", "if", "in", "into", "is", "it", "its",
    "itself", "just", "keep", "less", "let", "like", "make", "many", "may", "me",
    "might", "more", "most", "much", "must", "my", "myself", "need", "neither", "no",
    "nor", "not", "now", "of", "off", "often", "on", "once", "one", "only", "or",
    "other", "others", "our", "ours", "ourselves", "out", "over", "own", "part", "per",
    "perhaps", "please", "put", "rather", "same", "see", "seem", "seemed", "seeming",
    "seems", "several", "she", "should", "show", "shown", "shows", "since", "so",
    "some", "still", "such", "take", "than", "that", "the", "their", "theirs", "them",
    "themselves", "then", "there", "therefore", "these", "they", "this", "those",
    "though", "three", "through", "throughout", "thru", "thus", "to", "together",
    "too", "toward", "towards", "two", "under", "until", "up", "upon", "us", "use",
    "used", "using", "various", "very", "via", "was", "way", "we", "well", "were",
    "what", "whatever", "when", "whence", "whenever", "where", "whereas", "whereby",
    "wherein", "whereupon", "wherever", "whether", "which", "while", "whither", "who",
    "whoever", "whole", "whom", "whose", "why", "will", "with", "within", "without",
    "would", "yet", "you", "your", "yours", "yourself", "yourselves",
}

_WORD_TOKEN_RE = re.compile(r"\b[a-zA-Z][a-zA-Z-]{1,}\b")


def _percentile(values: list[int | float], p: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(values, p))


def compute_corpus_statistics(
    raw_path: Path,
    cleaned_path: Path,
    chunks_path: Path,
    clean_stats: dict[str, Any],
    chunk_stats: dict[str, Any],
    stats_output_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute detailed statistics on raw, cleaned, and chunked corpora."""
    raw_word_lens: list[int] = []
    raw_char_lens: list[int] = []
    with raw_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            txt = f"{rec.get('title', '')}\n\n{rec.get('abstract', '')}"
            raw_char_lens.append(len(txt))
            raw_word_lens.append(len(txt.split()))

    cleaned_word_lens: list[int] = []
    cleaned_char_lens: list[int] = []
    year_counts: Counter[int] = Counter()
    primary_cat_counts: Counter[str] = Counter()
    all_word_freq: Counter[str] = Counter()
    content_word_freq: Counter[str] = Counter()

    with cleaned_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            doc = json.loads(line)
            cleaned_word_lens.append(doc["word_count"])
            cleaned_char_lens.append(doc["char_count"])
            if doc.get("year") is not None:
                year_counts[int(doc["year"])] += 1
            if doc.get("primary_category"):
                primary_cat_counts[doc["primary_category"]] += 1

            tokens = [m.group(0).lower() for m in _WORD_TOKEN_RE.finditer(doc["text"])]
            all_word_freq.update(tokens)
            content_word_freq.update(t for t in tokens if t not in STOP_WORDS and len(t) >= 3)

    chunk_word_lens: list[int] = []
    chunk_char_lens: list[int] = []
    chunks_per_doc_counter: Counter[str] = Counter()
    with chunks_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            ch = json.loads(line)
            chunk_word_lens.append(ch["word_count"])
            chunk_char_lens.append(ch["char_count"])
            chunks_per_doc_counter[ch["doc_id"]] += 1

    chunks_per_doc_dist = Counter(chunks_per_doc_counter.values())

    raw_size_mb = round(raw_path.stat().st_size / (1024 * 1024), 2) if raw_path.exists() else 0.0
    cleaned_size_mb = round(cleaned_path.stat().st_size / (1024 * 1024), 2) if cleaned_path.exists() else 0.0
    chunks_size_mb = round(chunks_path.stat().st_size / (1024 * 1024), 2) if chunks_path.exists() else 0.0

    summary: dict[str, Any] = {
        "cleaning": clean_stats,
        "chunking": chunk_stats,
        "file_sizes_mb": {
            "raw_jsonl": raw_size_mb,
            "cleaned_jsonl": cleaned_size_mb,
            "chunks_jsonl": chunks_size_mb,
        },
        "doc_length_words": {
            "raw_min": min(raw_word_lens) if raw_word_lens else 0,
            "raw_mean": round(statistics.mean(raw_word_lens), 2) if raw_word_lens else 0.0,
            "raw_median": round(statistics.median(raw_word_lens), 2) if raw_word_lens else 0.0,
            "raw_max": max(raw_word_lens) if raw_word_lens else 0,
            "cleaned_min": min(cleaned_word_lens) if cleaned_word_lens else 0,
            "cleaned_mean": round(statistics.mean(cleaned_word_lens), 2) if cleaned_word_lens else 0.0,
            "cleaned_median": round(statistics.median(cleaned_word_lens), 2) if cleaned_word_lens else 0.0,
            "cleaned_p95": round(_percentile(cleaned_word_lens, 95), 2),
            "cleaned_max": max(cleaned_word_lens) if cleaned_word_lens else 0,
        },
        "doc_length_chars": {
            "raw_mean": round(statistics.mean(raw_char_lens), 2) if raw_char_lens else 0.0,
            "cleaned_min": min(cleaned_char_lens) if cleaned_char_lens else 0,
            "cleaned_mean": round(statistics.mean(cleaned_char_lens), 2) if cleaned_char_lens else 0.0,
            "cleaned_median": round(statistics.median(cleaned_char_lens), 2) if cleaned_char_lens else 0.0,
            "cleaned_max": max(cleaned_char_lens) if cleaned_char_lens else 0,
        },
        "chunk_length_words": {
            "min": min(chunk_word_lens) if chunk_word_lens else 0,
            "mean": round(statistics.mean(chunk_word_lens), 2) if chunk_word_lens else 0.0,
            "median": round(statistics.median(chunk_word_lens), 2) if chunk_word_lens else 0.0,
            "p95": round(_percentile(chunk_word_lens, 95), 2),
            "max": max(chunk_word_lens) if chunk_word_lens else 0,
        },
        "chunk_length_chars": {
            "min": min(chunk_char_lens) if chunk_char_lens else 0,
            "mean": round(statistics.mean(chunk_char_lens), 2) if chunk_char_lens else 0.0,
            "median": round(statistics.median(chunk_char_lens), 2) if chunk_char_lens else 0.0,
            "max": max(chunk_char_lens) if chunk_char_lens else 0,
        },
        "chunks_per_doc_distribution": {
            str(k): v for k, v in sorted(chunks_per_doc_dist.items())
        },
        "year_distribution": {str(k): v for k, v in sorted(year_counts.items())},
        "top_primary_categories": primary_cat_counts.most_common(10),
        "vocabulary_size_content": len(content_word_freq),
        "vocabulary_size_all": len(all_word_freq),
        "top_20_content_words": content_word_freq.most_common(20),
        "top_20_all_words": all_word_freq.most_common(20),
    }

    stats_output_path.parent.mkdir(parents=True, exist_ok=True)
    with stats_output_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    distributions = {
        "cleaned_word_lens": cleaned_word_lens,
        "cleaned_char_lens": cleaned_char_lens,
        "chunk_word_lens": chunk_word_lens,
        "chunks_per_doc_dist": chunks_per_doc_dist,
        "top_20_content_words": summary["top_20_content_words"],
        "top_primary_categories": summary["top_primary_categories"],
    }
    return summary, distributions


def generate_charts(
    summary: dict[str, Any],
    distributions: dict[str, Any],
    figures_dir: Path,
) -> list[Path]:
    """Generate publication-quality charts in Ukrainian for the Lab 2 report."""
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

    # 1. Document length distribution (words & characters)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=220)
    w_lens = distributions["cleaned_word_lens"]
    c_lens = distributions["cleaned_char_lens"]

    axes[0].hist(w_lens, bins=32, color="#2B6CB0", edgecolor="white", alpha=0.88)
    mean_w = summary["doc_length_words"]["cleaned_mean"]
    med_w = summary["doc_length_words"]["cleaned_median"]
    axes[0].axvline(mean_w, color="#C53030", linestyle="--", linewidth=1.6, label=f"Середнє: {mean_w:.1f}")
    axes[0].axvline(med_w, color="#2F855A", linestyle=":", linewidth=1.8, label=f"Медіана: {med_w:.1f}")
    axes[0].axvline(200, color="#D69E2E", linestyle="-.", linewidth=1.5, label="Поріг чанка (200 слів)")
    axes[0].set_title("Розподіл довжини документів (у словах)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Кількість слів у документі", fontsize=10)
    axes[0].set_ylabel("Кількість документів", fontsize=10)
    axes[0].grid(True, axis="y")
    axes[0].legend(fontsize=8.5, frameon=True)

    axes[1].hist(c_lens, bins=32, color="#319795", edgecolor="white", alpha=0.88)
    mean_c = summary["doc_length_chars"]["cleaned_mean"]
    med_c = summary["doc_length_chars"]["cleaned_median"]
    axes[1].axvline(mean_c, color="#C53030", linestyle="--", linewidth=1.6, label=f"Середнє: {mean_c:.0f}")
    axes[1].axvline(med_c, color="#2F855A", linestyle=":", linewidth=1.8, label=f"Медіана: {med_c:.0f}")
    axes[1].set_title("Розподіл довжини документів (у символах)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Кількість символів у документі", fontsize=10)
    axes[1].set_ylabel("Кількість документів", fontsize=10)
    axes[1].grid(True, axis="y")
    axes[1].legend(fontsize=8.5, frameon=True)

    fig.suptitle(
        f"Характеристика довжин очищеного корпусу arXiv cs.LG (N = {summary['cleaning']['cleaned_doc_count']})",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    p1 = figures_dir / "doc_length_distribution.png"
    fig.savefig(p1, dpi=220, bbox_inches="tight")
    plt.close(fig)
    generated.append(p1)

    # 2. Chunk size distribution & chunks per document
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=220)
    ch_lens = distributions["chunk_word_lens"]
    axes[0].hist(ch_lens, bins=25, color="#553C9A", edgecolor="white", alpha=0.88)
    avg_ch = summary["chunk_length_words"]["mean"]
    axes[0].axvline(avg_ch, color="#C53030", linestyle="--", linewidth=1.6, label=f"Середнє: {avg_ch:.1f} слів")
    axes[0].set_title("Розподіл розміру чанків (у словах)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Кількість слів у чанку", fontsize=10)
    axes[0].set_ylabel("Кількість чанків", fontsize=10)
    axes[0].grid(True, axis="y")
    axes[0].legend(fontsize=9, frameon=True)

    cpd = distributions["chunks_per_doc_dist"]
    xs = sorted(cpd.keys())
    ys = [cpd[k] for k in xs]
    bars = axes[1].bar([str(x) for x in xs], ys, color="#2B6CB0", width=0.55, edgecolor="white")
    for bar, val in zip(bars, ys):
        pct = 100.0 * val / max(1, summary["cleaning"]["cleaned_doc_count"])
        axes[1].text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(ys) * 0.015,
            f"{val}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[1].set_ylim(0, max(ys) * 1.18 if ys else 10)
    axes[1].set_title("Кількість чанків на один документ", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Кількість чанків у документі", fontsize=10)
    axes[1].set_ylabel("Кількість документів", fontsize=10)
    axes[1].grid(True, axis="y")

    fig.suptitle(
        f"Результати чанкування корпусу (розмір = {summary['chunking']['chunk_size_words']} слів, "
        f"перекриття = {int(summary['chunking']['overlap_ratio']*100)}%, усього {summary['chunking']['total_chunks']} чанків)",
        fontsize=11.5,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    p2 = figures_dir / "chunk_size_distribution.png"
    fig.savefig(p2, dpi=220, bbox_inches="tight")
    plt.close(fig)
    generated.append(p2)

    # 3. Top-20 most frequent domain words
    top20 = distributions["top_20_content_words"]
    words = [w for w, _ in reversed(top20)]
    counts = [c for _, c in reversed(top20)]

    fig, ax = plt.subplots(figsize=(9.5, 5.8), dpi=220)
    colors = plt.cm.Blues(np.linspace(0.45, 0.88, len(words)))
    bars = ax.barh(words, counts, color=colors, edgecolor="white", height=0.72)
    max_c = max(counts) if counts else 1
    for bar, val in zip(bars, counts):
        ax.text(
            val + max_c * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{val:,}".replace(",", " "),
            va="center",
            ha="left",
            fontsize=8.8,
        )
    ax.set_xlim(0, max_c * 1.14)
    ax.set_title("Топ-20 найчастотніших змістовних слів у корпусі arXiv cs.LG", fontsize=12, fontweight="bold")
    ax.set_xlabel("Частота входжень у корпусі (без англійських стоп-слів)", fontsize=10)
    ax.grid(True, axis="x")
    plt.tight_layout()
    p3 = figures_dir / "top20_words.png"
    fig.savefig(p3, dpi=220, bbox_inches="tight")
    plt.close(fig)
    generated.append(p3)

    print(f"[charts] Generated {len(generated)} figures in {figures_dir}", flush=True)
    return generated
