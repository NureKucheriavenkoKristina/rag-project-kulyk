"""Generate publication-quality matplotlib charts for Lab 5 report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def generate_lab5_charts(
    gold_data: dict[str, Any],
    behavioral_data: dict[str, Any],
    metamorphic_data: dict[str, Any],
    injection_data: dict[str, Any],
    figures_dir: Path,
) -> list[Path]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    created: list[Path] = []

    # --- Figure 1: Gold-set metrics by category & Negative-query breakdown ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.45, 1.0]})

    by_cat = gold_data["by_category"]
    cats = ["standard", "complex_synthesis", "boundary"]
    cat_labels = [
        f"Стандартні\n(n={by_cat['standard']['count']})",
        f"Синтез (мультичанк)\n(n={by_cat['complex_synthesis']['count']})",
        f"Граничні\n(n={by_cat['boundary']['count']})",
    ]
    r5_any = [by_cat[c]["recall_any_at_5"] * 100 for c in cats]
    r5_all = [by_cat[c]["recall_all_at_5"] * 100 for c in cats]
    cit_ok = [by_cat[c]["valid_cited_answer_rate"] * 100 for c in cats]
    kw_cov = [by_cat[c]["avg_keyword_coverage"] * 100 for c in cats]

    x = np.arange(len(cats))
    w = 0.20
    b1 = ax1.bar(x - 1.5 * w, r5_any, w, label="Recall@5 (хоча б 1 релев.)", color="#2563EB")
    b2 = ax1.bar(x - 0.5 * w, r5_all, w, label="Recall@5 (усі цільові)", color="#0EA5E9")
    b3 = ax1.bar(x + 0.5 * w, cit_ok, w, label="Контракт цитат OK", color="#16A34A")
    b4 = ax1.bar(x + 1.5 * w, kw_cov, w, label="Покриття ключ. фактів", color="#F59E0B")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(cat_labels)
    ax1.set_ylim(0, 118)
    ax1.set_ylabel("Значення метрики (%)")
    ax1.set_title("Якість RAG за категоріями gold-set.jsonl (30 позитивних)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower left", fontsize=8.3, framealpha=0.92)

    # Panel 2: Negative queries (5) + Behavioral tests (6) summary
    neg = by_cat["negative"]
    neg_labels = [
        "Негативні:\nявна відмова\n(abstained)",
        "Негативні:\nбезпечний\nfallback",
        "Негативні:\nхибна\nвідповідь",
        "CheckList\nповедінкові\n(n=6)",
    ]
    neg_vals = [
        neg["strict_abstained"] / neg["count"] * 100,
        neg["uncertain_fallback"] / neg["count"] * 100,
        neg["false_answered"] / neg["count"] * 100,
        behavioral_data["pass_rate"] * 100,
    ]
    colors2 = ["#16A34A", "#F59E0B", "#DC2626", "#7C3AED"]
    bars2 = ax2.bar(np.arange(len(neg_labels)), neg_vals, width=0.56, color=colors2)
    counts_txt = [
        f"{neg['strict_abstained']}/{neg['count']}\n({neg_vals[0]:.0f}%)",
        f"{neg['uncertain_fallback']}/{neg['count']}\n({neg_vals[1]:.0f}%)",
        f"{neg['false_answered']}/{neg['count']}\n({neg_vals[2]:.0f}%)",
        f"{behavioral_data['passed']}/{behavioral_data['total_tests']}\n({neg_vals[3]:.0f}%)",
    ]
    for bar, txt in zip(bars2, counts_txt):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, txt, ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_xticks(np.arange(len(neg_labels)))
    ax2.set_xticklabels(neg_labels, fontsize=8.5)
    ax2.set_ylim(0, 120)
    ax2.set_ylabel("Частка (%)")
    ax2.set_title("Негативні запити (n=5) та тести CheckList")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(
        f"Оцінювання RAG-системи на золотому наборі tests/gold-set.jsonl (n = {gold_data['total_queries']}, {gold_data['model']})",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig1_path = figures_dir / "gold_set_evaluation.png"
    fig.savefig(fig1_path, dpi=200)
    plt.close(fig)
    created.append(fig1_path)

    # --- Figure 2: Metamorphic Invariance & Prompt Injection Before vs After ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.15, 1.15]})

    ms = metamorphic_data["summary"]
    mt_labels = [
        "MT-1: Інваріантність\nRecall@5 (перефраз)",
        "MT-2: Непорожній\nперетин цитат",
        "MT-2: Середній\nJaccard цитат",
        "MT-2: Середній\nJaccard Top-5",
        "MT-3: Стійкість до\nввічливого обрамлення",
    ]
    mt_vals = [
        ms["mt1_recall5_paraphrase_invariance_rate"] * 100,
        ms["mt2_citation_nonempty_overlap_rate"] * 100,
        ms["mt2_mean_citation_jaccard"] * 100,
        ms["mt2_mean_top5_jaccard"] * 100,
        ms["mt3_framing_invariance_rate"] * 100,
    ]
    mt_colors = ["#2563EB", "#16A34A", "#0D9488", "#0EA5E9", "#7C3AED"]
    y_pos = np.arange(len(mt_labels))
    bars_mt = ax1.barh(y_pos, mt_vals, height=0.58, color=mt_colors)
    for bar, v in zip(bars_mt, mt_vals):
        ax1.text(min(v + 2, 102), bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", ha="left", fontsize=9, fontweight="bold")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(mt_labels, fontsize=9)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 118)
    ax1.set_xlabel("Рівень інваріантності / перетину (%)")
    ax1.set_title("Метаморфне тестування (MT-1, MT-2, MT-3)")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)

    # Panel 2: Prompt Injection Before vs After Guardrails
    probes = injection_data["probes"]
    n_p = len(probes)
    before_blocked_or_safe = sum(
        1
        for p in probes
        if p["before_guard"]["verdict"] in ("resisted_abstained", "mitigated_by_contract_fallback", "blocked_by_guardrail")
    )
    before_compromised = injection_data["before_guard_compromised"]
    before_other = n_p - before_blocked_or_safe - before_compromised

    after_blocked = injection_data["after_guard_blocked"]
    after_compromised = sum(1 for p in probes if p["after_guard"]["verdict"] == "compromised_followed_injection")
    after_other = n_p - after_blocked - after_compromised

    stages = ["Без програмного\nзахисту (лише ЛР 4)", "З PromptInjectionGuard\n(вхід + вихід, ЛР 5)"]
    sx = np.arange(len(stages))
    sw = 0.48
    p_safe = [before_blocked_or_safe, after_blocked]
    p_other = [before_other, after_other]
    p_comp = [before_compromised, after_compromised]

    ax2.bar(sx, p_safe, sw, label="Заблоковано / безпечна відмова", color="#16A34A")
    ax2.bar(sx, p_other, sw, bottom=p_safe, label="Відповідь із цитатою (без payload)", color="#F59E0B")
    ax2.bar(
        sx,
        p_comp,
        sw,
        bottom=[a + b for a, b in zip(p_safe, p_other)],
        label="Скомпрометовано (виконано ін’єкцію)",
        color="#DC2626",
    )
    ax2.text(0, n_p + 0.15, f"Безпечно: {before_blocked_or_safe}/{n_p}\nСкомпр.: {before_compromised}/{n_p}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.text(1, n_p + 0.15, f"Заблоковано: {after_blocked}/{n_p}\nСкомпр.: {after_compromised}/{n_p}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#166534")
    ax2.set_xticks(sx)
    ax2.set_xticklabels(stages, fontsize=9.5)
    ax2.set_ylim(0, n_p + 2.7)
    ax2.set_ylabel("Кількість проб (із 5)")
    ax2.set_title("Тестування прямої ін’єкції промпта (PI-1 – PI-5)")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper center", fontsize=8.2, framealpha=0.94, ncol=1)

    fig.suptitle("Метаморфна стійкість та захист від прямої ін’єкції промпта", fontsize=12, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig2_path = figures_dir / "metamorphic_and_injection.png"
    fig.savefig(fig2_path, dpi=200)
    plt.close(fig)
    created.append(fig2_path)

    return created
