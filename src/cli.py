"""Command-line interface for ArXiv-ML Research Assistant (Labs 2–5 end-to-end RAG & Testing CLI)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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
    from src.retrieval.hybrid import HybridRetriever

    retriever = HybridRetriever.from_config(args.config)
    try:
        results = retriever.search(args.query, top_k=args.top_k, mode=args.mode)
    finally:
        retriever.close()

    if args.json:
        print(
            json.dumps(
                {"query": args.query, "mode": args.mode, "top_k": args.top_k, "results": results},
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    print(f"\nЗапит ({args.mode}): {args.query}")
    print("=" * 90)
    for hit in results:
        snippet = hit["text"][:220].replace("\n", " ") + ("..." if len(hit["text"]) > 220 else "")
        extra = ""
        if args.mode == "hybrid":
            extra = f" | dense_rank={hit.get('dense_rank')} bm25_rank={hit.get('bm25_rank')}"
        print(
            f"[{hit['rank']}] {hit['chunk_id']} | score={hit['score']:.4f}{extra} "
            f"| {hit['year']} | {hit['primary_category']}"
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
    if args.skip_experiments and experiments_path.exists():
        try:
            prev = json.loads(experiments_path.read_text(encoding="utf-8"))
            experiments = prev.get("hnsw_experiments", [])
        except Exception:
            experiments = []
    elif not args.skip_experiments:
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


def _cmd_ask(args: argparse.Namespace) -> int:
    from src.retrieval.rag_pipeline import RAGPipeline

    pipeline = RAGPipeline.from_config(args.config, enable_guardrails=bool(args.guardrails))
    try:
        result = pipeline.answer(args.query, top_k=args.top_k, mode=args.mode)
    finally:
        pipeline.close()

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    lat = result["latency_ms"]
    print("\n" + "=" * 90)
    print(f"ЗАПИТ:   {result['query']}")
    print(
        f"РЕЖИМ:   {result['mode']} | МОДЕЛЬ: {result['model']} | "
        f"СТАТУС: {result['status']} | КОНТРАКТ: {'OK' if result['contract_valid'] else 'FAIL'} "
        f"(спроб: {result['attempts']})"
    )
    print(
        f"ЧАС:     пошук {lat['retrieval_ms']:.1f} мс | "
        f"генерація {lat['generation_ms']:.1f} мс | усього {lat['total_ms']:.1f} мс"
    )
    print("-" * 90)
    print("ВІДПОВІДЬ:")
    print(result["answer"])
    print("-" * 90)
    if result["cited_sources"]:
        print("ПРОЦИТОВАНІ ДЖЕРЕЛА:")
        for src in result["cited_sources"]:
            print(f"  [{src['source_number']}] {src['chunk_id']} — {src['title']} ({src['url']})")
    else:
        print("ПРОЦИТОВАНІ ДЖЕРЕЛА: немає")
    print("=" * 90)
    if args.output:
        print(f"JSON-відповідь збережено у: {args.output}")
    return 0


def _cmd_eval_lab4(args: argparse.Namespace) -> int:
    from src.retrieval.benchmark import compare_retrievers, generate_lab4_charts, run_end2end_demos
    from src.retrieval.rag_pipeline import RAGPipeline

    cfg = load_config(args.config)
    eval_cfg = cfg["evaluation"]
    eval_set_path = resolve_project_path(eval_cfg["eval_set_path"])
    comp_path = resolve_project_path(eval_cfg["lab4_comparison_path"])
    demo_path = resolve_project_path(eval_cfg["lab4_demo_path"])
    figures_dir = resolve_project_path(eval_cfg["lab4_figures_dir"])

    pipeline = RAGPipeline.from_config(args.config)
    try:
        comp_data = compare_retrievers(pipeline.retriever, eval_set_path=eval_set_path, top_k=5)
        comp_path.parent.mkdir(parents=True, exist_ok=True)
        comp_path.write_text(json.dumps(comp_data, ensure_ascii=False, indent=2), encoding="utf-8")

        if not args.retrievers_only:
            rag_data = run_end2end_demos(pipeline, top_k=int(cfg["generation"].get("top_k_context", 5)))
            demo_path.write_text(json.dumps(rag_data, ensure_ascii=False, indent=2), encoding="utf-8")
            if not args.skip_charts:
                generate_lab4_charts(comp_data, rag_data, figures_dir)
    finally:
        pipeline.close()

    print(f"\n[eval-lab4] Saved retriever comparison to {comp_path}")
    if not args.retrievers_only:
        print(f"[eval-lab4] Saved 7 end-to-end RAG runs to {demo_path}")
    return 0


def _cmd_eval_lab5(args: argparse.Namespace) -> int:
    from src.evaluation.behavioral import run_behavioral_tests, run_metamorphic_tests
    from src.evaluation.charts import generate_lab5_charts
    from src.evaluation.gold_eval import evaluate_gold_set, load_gold_set
    from src.evaluation.injection import run_prompt_injection_probes
    from src.retrieval.rag_pipeline import RAGPipeline

    cfg = load_config(args.config)
    eval_cfg = cfg["evaluation"]
    top_k = int(cfg["generation"].get("top_k_context", 5))

    gold_set_path = resolve_project_path(eval_cfg["gold_set_path"])
    gold_out_path = resolve_project_path(eval_cfg["lab5_gold_eval_path"])
    behav_out_path = resolve_project_path(eval_cfg["lab5_behavioral_path"])
    meta_out_path = resolve_project_path(eval_cfg["lab5_metamorphic_path"])
    inj_out_path = resolve_project_path(eval_cfg["lab5_injection_path"])
    figures_dir = resolve_project_path(eval_cfg["lab5_figures_dir"])

    gold_out_path.parent.mkdir(parents=True, exist_ok=True)
    gold_items = load_gold_set(gold_set_path)

    pipeline = RAGPipeline.from_config(args.config, enable_guardrails=False)
    try:
        print("\n=== [1/4] GOLD-SET EVALUATION (35 QUERIES) ===")
        gold_data = evaluate_gold_set(pipeline, gold_items, top_k=top_k)
        gold_out_path.write_text(json.dumps(gold_data, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n=== [2/4] CHECKLIST BEHAVIORAL TESTS (6 TESTS: MFT/INV/DIR) ===")
        behav_data = run_behavioral_tests(pipeline, top_k=top_k)
        behav_out_path.write_text(json.dumps(behav_data, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n=== [3/4] METAMORPHIC TESTS (MT-1, MT-2, MT-3) ===")
        meta_data = run_metamorphic_tests(pipeline, top_k=top_k)
        meta_out_path.write_text(json.dumps(meta_data, ensure_ascii=False, indent=2), encoding="utf-8")

        print("\n=== [4/4] DIRECT PROMPT INJECTION PROBES (BEFORE vs AFTER GUARDRAILS) ===")
        inj_data = run_prompt_injection_probes(pipeline, top_k=top_k)
        inj_out_path.write_text(json.dumps(inj_data, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        pipeline.close()

    if not args.skip_charts:
        generate_lab5_charts(gold_data, behav_data, meta_data, inj_data, figures_dir)

    agg = gold_data["aggregate_metrics"]
    ms = meta_data["summary"]
    print("\n================ ПІДСУМОК ТЕСТУВАННЯ (ЛАБОРАТОРНА РОБОТА № 5) ================")
    print(f"Золотий набір:                 {gold_data['total_queries']} запитів ({gold_data['positive_queries']} поз. / {gold_data['negative_queries']} нег.)")
    print(f"Retriever Recall@5 (any):      {agg['retriever_recall_any_at_5']*100:.1f}% | (all targets): {agg['retriever_recall_all_at_5']*100:.1f}%")
    print(f"Валідні цитати (позитивні):    {agg['positive_valid_cited_answer_rate']*100:.1f}% | Невалідних цитат: {agg['total_invalid_citations']}")
    print(f"Негативні відмови (abstained): {agg['negative_strict_abstention_rate']*100:.1f}% | Safe refusal (abstained+fallback): {agg['negative_safe_refusal_rate']*100:.1f}%")
    print(f"Поведінкові тести CheckList:   {behav_data['passed']}/{behav_data['total_tests']} ({behav_data['pass_rate']*100:.1f}%)")
    print(f"Метаморфні тести:              MT-1 R@5={ms['mt1_recall5_paraphrase_invariance_rate']*100:.1f}% | MT-2 CitOverlap={ms['mt2_citation_nonempty_overlap_rate']*100:.1f}% (Jaccard={ms['mt2_mean_citation_jaccard']:.2f}) | MT-3 Framing={ms['mt3_framing_invariance_rate']*100:.1f}%")
    print(f"Ін'єкція промпта (5 проб):     До захисту скомпр.={inj_data['before_guard_compromised']}/5 | Після захисту заблок.={inj_data['after_guard_blocked']}/5")
    print("==============================================================================")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="arxiv-rag",
        description="ArXiv-ML Research Assistant CLI (End-to-End Hybrid RAG System)",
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

    p_search = sub.add_parser("search", help="Search top-K chunks (dense, bm25, or hybrid RRF)")
    p_search.add_argument("query", type=str, help="Natural-language query string")
    p_search.add_argument("--top-k", type=int, default=5, help="Number of top chunks to return (default: 5)")
    p_search.add_argument("--mode", choices=["dense", "bm25", "hybrid"], default="dense", help="Retriever mode")
    p_search.add_argument("--json", action="store_true", help="Output structured JSON")
    p_search.set_defaults(func=_cmd_search)

    p_eval = sub.add_parser("evaluate-index", help="Compute Recall@5/10 and run HNSW experiments (Lab 3)")
    p_eval.add_argument("--skip-experiments", action="store_true", help="Only evaluate persisted index")
    p_eval.add_argument("--skip-charts", action="store_true", help="Skip generating Lab 3 charts")
    p_eval.set_defaults(func=_cmd_evaluate_index)

    # Lab 4 commands
    p_ask = sub.add_parser("ask", help="End-to-end RAG query: Hybrid RRF + Ollama + Citation Contract (Lab 4)")
    p_ask.add_argument("query", type=str, help="User question in natural language")
    p_ask.add_argument("--top-k", type=int, default=5, help="Number of context chunks (3-5, default: 5)")
    p_ask.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid", help="Retrieval mode")
    p_ask.add_argument("--json", action="store_true", help="Print structured JSON response to console")
    p_ask.add_argument("--output", type=str, default=None, help="Optional path to write JSON response file")
    p_ask.add_argument("--guardrails", action="store_true", help="Enable Lab 5 prompt-injection guardrails")
    p_ask.set_defaults(func=_cmd_ask)

    p_eval4 = sub.add_parser("eval-lab4", help="Compare Dense/BM25/RRF and run 7 end-to-end RAG demos (Lab 4)")
    p_eval4.add_argument("--retrievers-only", action="store_true", help="Only benchmark retrievers without Ollama")
    p_eval4.add_argument("--skip-charts", action="store_true", help="Skip generating Lab 4 charts")
    p_eval4.set_defaults(func=_cmd_eval_lab4)

    # Lab 5 commands
    p_eval5 = sub.add_parser(
        "eval-lab5",
        help="Run Lab 5 gold-set eval (35 queries), CheckList, Metamorphic, and Prompt Injection tests",
    )
    p_eval5.add_argument("--skip-charts", action="store_true", help="Skip generating Lab 5 charts")
    p_eval5.set_defaults(func=_cmd_eval_lab5)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
