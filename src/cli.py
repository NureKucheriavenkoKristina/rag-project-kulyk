"""Command-line interface for ArXiv-ML Research Assistant (Lab 2 ingestion CLI)."""

from __future__ import annotations

import argparse
import json
import sys

from src.config import load_config, resolve_project_path
from src.ingestion.pipeline import run_ingestion_pipeline


def _cmd_ingest(args: argparse.Namespace) -> int:
    summary = run_ingestion_pipeline(
        config_path=args.config,
        limit_override=args.limit,
        force_download=args.force_download,
        skip_charts=args.skip_charts,
    )
    cl = summary["cleaning"]
    ch = summary["chunking"]
    print("\n=== ПІДСУМОК ПАЙПЛАЙНУ ЗБОРУ ДАНИХ ===")
    print(f"Документів до очищення:     {cl['raw_doc_count']}")
    print(f"Документів після очищення:  {cl['cleaned_doc_count']}")
    print(f"Видалено дублікатів:        {cl['duplicates_removed']}")
    print(f"Відфільтровано (<100 симв): {cl['filtered_short_docs']}")
    print(f"Згенеровано чанків:         {ch['total_chunks']}")
    print(f"Середній розмір чанка:      {ch['avg_chunk_words']} слів ({ch['avg_chunk_chars']} симв.)")
    print(f"Розмір chunks.jsonl:        {ch['output_file_mb']} МБ")
    return 0


def _cmd_inspect_sample(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    sample_path = resolve_project_path(cfg["dataset"]["sample_output_path"])
    if not sample_path.exists():
        print(f"Sample file not found: {sample_path}. Run 'ingest' first.", file=sys.stderr)
        return 1
    samples = json.loads(sample_path.read_text(encoding="utf-8"))
    for item in samples:
        print("=" * 80)
        print(
            f"#{item['sample_no']} | {item['doc_id']} | year={item['year']} | "
            f"cat={item['primary_category']} | chars: {item['raw_char_count']} -> {item['cleaned_char_count']} "
            f"({item['cleaned_word_count']} words)"
        )
        print(f"TITLE: {item['cleaned_title']}")
        print(f"ABSTRACT: {item['cleaned_abstract']}")
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    stats_path = resolve_project_path(cfg["dataset"]["stats_output_path"])
    if not stats_path.exists():
        print(f"Stats file not found: {stats_path}. Run 'ingest' first.", file=sys.stderr)
        return 1
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arxiv-rag",
        description="ArXiv-ML Research Assistant CLI (Lab 2: Data Collection & Preparation)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML settings file (default: config/settings.yaml)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_ingest = sub.add_parser("ingest", help="Run download, cleaning, chunking, and stats pipeline")
    p_ingest.add_argument("--limit", type=int, default=None, help="Override max_documents limit")
    p_ingest.add_argument("--force-download", action="store_true", help="Re-download raw corpus")
    p_ingest.add_argument("--skip-charts", action="store_true", help="Skip generating matplotlib charts")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_sample = sub.add_parser("inspect-sample", help="Print the 10 manually sampled documents")
    p_sample.set_defaults(func=_cmd_inspect_sample)

    p_stats = sub.add_parser("stats", help="Print JSON corpus statistics")
    p_stats.set_defaults(func=_cmd_stats)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
