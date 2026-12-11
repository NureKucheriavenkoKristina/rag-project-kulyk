"""Command-line interface for ArXiv-ML Research Assistant (Labs 2 & 3 CLI)."""

from __future__ import annotations

import argparse
import json
import sys

from src.config import load_config, resolve_project_path


def _cmd_ingest(args: argparse.Namespace) -> int:
    from src.ingestion.pipeline import run_ingestion_pipeline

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


def _cmd_build_index(args: argparse.Namespace) -> int:
    from src.embeddings.encoder import EmbeddingEncoder
    from src.embeddings.index import build_chroma_index, load_chunks_jsonl

    cfg = load_config(args.config)
    emb_cfg = cfg["embeddings"]
    vs_cfg = cfg["vector_store"]
    eval_cfg = cfg["evaluation"]

    chunks_path = resolve_project_path(cfg["dataset"]["chunks_output_path"])
    cache_path = resolve_project_path(emb_cfg["cache_path"])
    persist_dir = resolve_project_path(vs_cfg["persist_directory"])
    index_stats_path = resolve_project_path(eval_cfg["index_stats_path"])

    chunks = load_chunks_jsonl(chunks_path)
    texts = [c["text"] for c in chunks]

    encoder = EmbeddingEncoder(
        model_name=emb_cfg["model_name"],
        device=emb_cfg.get("device", "cpu"),
        normalize_embeddings=bool(emb_cfg.get("normalize_embeddings", True)),
    )
    vectors, enc_stats = encoder.encode_or_load_corpus(
        texts=texts,
        cache_path=cache_path,
        batch_size=int(emb_cfg.get("batch_size", 64)),
        force=args.force_encode,
    )

    idx_stats = build_chroma_index(
        chunks=chunks,
        embeddings=vectors,
        persist_directory=persist_dir,
        collection_name=vs_cfg["collection_name"],
        space=args.space or vs_cfg.get("space", "cosine"),
        hnsw_m=args.hnsw_m if args.hnsw_m is not None else int(vs_cfg.get("hnsw_m", 16)),
        hnsw_construction_ef=(
            args.ef_construction
            if args.ef_construction is not None
            else int(vs_cfg.get("hnsw_construction_ef", 200))
        ),
        hnsw_search_ef=(
            args.ef_search
            if args.ef_search is not None
            else int(vs_cfg.get("hnsw_search_ef", 100))
        ),
        upsert_batch_size=int(vs_cfg.get("upsert_batch_size", 500)),
        recreate=True,
    )

    payload = {
        "model_name": emb_cfg["model_name"],
        "device": emb_cfg.get("device", "cpu"),
        "normalize_embeddings": bool(emb_cfg.get("normalize_embeddings", True)),
        "encoding": enc_stats,
        "index": idx_stats,
    }
    index_stats_path.parent.mkdir(parents=True, exist_ok=True)
    index_stats_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== ПІДСУМОК ПОБУДОВИ ВЕКТОРНОГО ІНДЕКСУ ===")
    print(f"Модель ембедингів:   {payload['model_name']}")
    print(f"Кількість векторів:  {idx_stats['num_vectors']}")
    print(f"Розмірність:         {idx_stats['dimension']}")
    print(f"Метрика / HNSW:      {idx_stats['space']} (M={idx_stats['hnsw_m']}, ef_c={idx_stats['hnsw_construction_ef']}, ef_s={idx_stats['hnsw_search_ef']})")
    print(f"Розмір на диску:     {idx_stats['disk_size_mb']} МБ ({idx_stats['disk_size_bytes']} байтів)")
    print(f"Час побудови індексу:{idx_stats['index_build_seconds']} с")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    from src.embeddings.index import DenseRetriever

    cfg = load_config(args.config)
    emb_cfg = cfg["embeddings"]
    vs_cfg = cfg["vector_store"]

    retriever = DenseRetriever(
        persist_directory=resolve_project_path(vs_cfg["persist_directory"]),
        collection_name=vs_cfg["collection_name"],
        model_name=emb_cfg["model_name"],
        device=emb_cfg.get("device", "cpu"),
        normalize_embeddings=bool(emb_cfg.get("normalize_embeddings", True)),
    )
    results = retriever.search(args.query, top_k=args.top_k)

    if args.json:
        print(json.dumps({"query": args.query, "top_k": args.top_k, "results": results}, ensure_ascii=False, indent=2))
        return 0

    print(f"\nЗапит: {args.query}")
    print("=" * 90)
    for hit in results:
        snippet = hit["text"][:220].replace("\n", " ") + ("..." if len(hit["text"]) > 220 else "")
        print(
            f"[{hit['rank']}] {hit['chunk_id']} | similarity={hit['similarity']:.4f} "
            f"(dist={hit['distance']:.4f}) | {hit['year']} | {hit['primary_category']}"
        )
        print(f"    Title: {hit['title']}")
        print(f"    Text:  {snippet}\n")
    return 0


def _cmd_evaluate_index(args: argparse.Namespace) -> int:
    from src.embeddings.encoder import EmbeddingEncoder
    from src.embeddings.evaluate import (
        evaluate_retriever,
        generate_lab3_charts,
        load_eval_set,
        run_demo_queries,
        run_hnsw_experiments,
    )
    from src.embeddings.index import DenseRetriever, load_chunks_jsonl

    cfg = load_config(args.config)
    emb_cfg = cfg["embeddings"]
    vs_cfg = cfg["vector_store"]
    eval_cfg = cfg["evaluation"]

    chunks_path = resolve_project_path(cfg["dataset"]["chunks_output_path"])
    cache_path = resolve_project_path(emb_cfg["cache_path"])
    persist_dir = resolve_project_path(vs_cfg["persist_directory"])
    eval_set_path = resolve_project_path(eval_cfg["eval_set_path"])
    experiments_path = resolve_project_path(eval_cfg["experiments_path"])
    demo_path = resolve_project_path(eval_cfg["demo_queries_path"])
    figures_dir = resolve_project_path(eval_cfg["figures_dir"])

    eval_pairs = load_eval_set(eval_set_path)
    encoder = EmbeddingEncoder(
        model_name=emb_cfg["model_name"],
        device=emb_cfg.get("device", "cpu"),
        normalize_embeddings=bool(emb_cfg.get("normalize_embeddings", True)),
    )

    retriever = DenseRetriever(
        persist_directory=persist_dir,
        collection_name=vs_cfg["collection_name"],
        encoder=encoder,
    )

    main_eval = evaluate_retriever(retriever, eval_pairs, max_k=10)
    demos = run_demo_queries(retriever, top_k=5)
    retriever.close()

    experiments: list[dict] = []
    if not args.skip_experiments:
        chunks = load_chunks_jsonl(chunks_path)
        vectors, _ = encoder.encode_or_load_corpus(
            texts=[c["text"] for c in chunks],
            cache_path=cache_path,
            batch_size=int(emb_cfg.get("batch_size", 64)),
            force=False,
        )
        experiments = run_hnsw_experiments(
            chunks=chunks,
            corpus_embeddings=vectors,
            eval_pairs=eval_pairs,
            encoder=encoder,
        )

    experiments_path.parent.mkdir(parents=True, exist_ok=True)
    experiments_path.write_text(
        json.dumps({"main_index_eval": main_eval, "hnsw_experiments": experiments}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    demo_path.write_text(json.dumps(demos, ensure_ascii=False, indent=2), encoding="utf-8")

    if experiments and not args.skip_charts:
        generate_lab3_charts(experiments, main_eval, figures_dir)

    cm = main_eval["chunk_level"]
    dm = main_eval["doc_level"]
    print("\n=== РЕЗУЛЬТАТИ ОЦІНЮВАННЯ ВЕКТОРНОГО ІНДЕКСУ ===")
    print(f"Оцінювальний набір:      {main_eval['num_queries']} пар ({eval_set_path.name})")
    print(f"Chunk-level Recall@1:    {cm['recall_at_1']*100:.1f}%")
    print(f"Chunk-level Recall@5:    {cm['recall_at_5']*100:.1f}%")
    print(f"Chunk-level Recall@10:   {cm['recall_at_10']*100:.1f}%")
    print(f"Chunk-level MRR@10:      {cm['mrr_at_10']:.4f}")
    print(f"Doc-level   Recall@5:    {dm['recall_at_5']*100:.1f}%")
    print(f"Doc-level   Recall@10:   {dm['recall_at_10']*100:.1f}%")
    print(f"Середня затримка запиту: {main_eval['avg_latency_ms']:.2f} мс")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arxiv-rag",
        description="ArXiv-ML Research Assistant CLI (Labs 2–3: Ingestion & Vector Search)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to YAML settings file (default: config/settings.yaml)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Lab 2 commands
    p_ingest = sub.add_parser("ingest", help="Run Lab 2 download, cleaning, chunking, and stats pipeline")
    p_ingest.add_argument("--limit", type=int, default=None, help="Override max_documents limit")
    p_ingest.add_argument("--force-download", action="store_true", help="Re-download raw corpus")
    p_ingest.add_argument("--skip-charts", action="store_true", help="Skip generating matplotlib charts")
    p_ingest.set_defaults(func=_cmd_ingest)

    p_sample = sub.add_parser("inspect-sample", help="Print the 10 manually sampled documents (Lab 2)")
    p_sample.set_defaults(func=_cmd_inspect_sample)

    p_stats = sub.add_parser("stats", help="Print JSON corpus statistics (Lab 2)")
    p_stats.set_defaults(func=_cmd_stats)

    # Lab 3 commands
    p_build = sub.add_parser("build-index", help="Encode chunks and build persistent ChromaDB index (Lab 3)")
    p_build.add_argument("--force-encode", action="store_true", help="Recompute embeddings ignoring cache")
    p_build.add_argument("--space", choices=["cosine", "l2", "ip"], default=None, help="HNSW distance metric")
    p_build.add_argument("--hnsw-m", type=int, default=None, help="HNSW graph M parameter")
    p_build.add_argument("--ef-construction", type=int, default=None, help="HNSW construction_ef parameter")
    p_build.add_argument("--ef-search", type=int, default=None, help="HNSW search_ef parameter")
    p_build.set_defaults(func=_cmd_build_index)

    p_search = sub.add_parser("search", help="Search top-K nearest chunks in ChromaDB index (Lab 3)")
    p_search.add_argument("query", type=str, help="Natural-language query string")
    p_search.add_argument("--top-k", type=int, default=5, help="Number of top chunks to return (default: 5)")
    p_search.add_argument("--json", action="store_true", help="Output structured JSON")
    p_search.set_defaults(func=_cmd_search)

    p_eval = sub.add_parser("evaluate-index", help="Compute Recall@5/10 and run HNSW experiments (Lab 3)")
    p_eval.add_argument("--skip-experiments", action="store_true", help="Only evaluate persisted index")
    p_eval.add_argument("--skip-charts", action="store_true", help="Skip generating Lab 3 charts")
    p_eval.set_defaults(func=_cmd_evaluate_index)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
