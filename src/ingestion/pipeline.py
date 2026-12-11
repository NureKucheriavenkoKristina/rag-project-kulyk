"""End-to-end data ingestion pipeline orchestrating download, cleaning, chunking, and stats."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.config import load_config, resolve_project_path
from src.ingestion.chunk import chunk_corpus
from src.ingestion.clean import clean_corpus
from src.ingestion.download import download_arxiv_corpus
from src.ingestion.stats import compute_corpus_statistics, generate_charts


def run_ingestion_pipeline(
    config_path: str | Path | None = None,
    limit_override: int | None = None,
    force_download: bool = False,
    skip_charts: bool = False,
) -> dict[str, Any]:
    """Execute the full Lab 2 pipeline: download -> clean -> chunk -> stats -> charts."""
    cfg = load_config(config_path)
    ds_cfg = cfg["dataset"]
    cl_cfg = cfg["cleaning"]
    ch_cfg = cfg["chunking"]

    raw_path = resolve_project_path(ds_cfg["raw_output_path"])
    cleaned_path = resolve_project_path(ds_cfg["cleaned_output_path"])
    chunks_path = resolve_project_path(ds_cfg["chunks_output_path"])
    stats_path = resolve_project_path(ds_cfg["stats_output_path"])
    sample_path = resolve_project_path(ds_cfg["sample_output_path"])
    figures_dir = stats_path.parent / "figures"

    max_docs = limit_override if limit_override is not None else int(ds_cfg["max_documents"])

    download_info = download_arxiv_corpus(
        output_path=raw_path,
        category=ds_cfg["category"],
        year_range=(int(ds_cfg["year_range"][0]), int(ds_cfg["year_range"][1])),
        max_documents=max_docs,
        batch_size=int(ds_cfg.get("batch_size", 500)),
        request_delay=float(ds_cfg.get("request_delay_seconds", 3.1)),
        primary_category_only=bool(ds_cfg.get("primary_category_only", False)),
        force=force_download,
    )

    clean_stats = clean_corpus(
        raw_path=raw_path,
        cleaned_path=cleaned_path,
        sample_path=sample_path,
        min_chars=int(cl_cfg.get("min_chars", 100)),
        unicode_form=str(cl_cfg.get("normalize_unicode", "NFC")),
        do_strip_html=bool(cl_cfg.get("strip_html", True)),
        do_normalize_ws=bool(cl_cfg.get("normalize_whitespace", True)),
        deduplicate=bool(cl_cfg.get("deduplicate_by_id", True)),
        sample_size=int(cl_cfg.get("manual_sample_size", 10)),
        sample_seed=int(cl_cfg.get("manual_sample_seed", 42)),
    )

    chunk_stats = chunk_corpus(
        cleaned_path=cleaned_path,
        chunks_path=chunks_path,
        chunk_size=int(ch_cfg.get("chunk_size", 200)),
        overlap_ratio=float(ch_cfg.get("chunk_overlap_ratio", 0.15)),
    )

    summary, distributions = compute_corpus_statistics(
        raw_path=raw_path,
        cleaned_path=cleaned_path,
        chunks_path=chunks_path,
        clean_stats=clean_stats,
        chunk_stats=chunk_stats,
        stats_output_path=stats_path,
    )
    summary["download"] = download_info

    # Persist updated summary including download info
    import json

    with stats_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    if not skip_charts:
        generate_charts(summary, distributions, figures_dir)

    print(f"[pipeline] Completed successfully. Stats saved to {stats_path}", flush=True)
    return summary
