"""Behavioral (CheckList) and Metamorphic testing for the RAG system (Lab 5, Tasks 3–4)."""

from __future__ import annotations

from typing import Any

from src.retrieval.rag_pipeline import RAGPipeline


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def run_behavioral_tests(pipeline: RAGPipeline, top_k: int = 5) -> dict[str, Any]:
    """Execute 6 CheckList behavioral tests covering MFT, INV, and DIR (Ribeiro et al., 2020)."""
    results: list[dict[str, Any]] = []

    # --- MFT-1: Minimum Functionality (exact numeric fact in tail chunk) ---
    print("[behavioral] BH-1 (MFT): DecDEC 3-bit Llama-3-8B perplexity...")
    r1 = pipeline.answer(
        "What perplexity change does DecDEC achieve for a 3-bit Llama-3-8B-Instruct model?",
        top_k=top_k,
        mode="hybrid",
    )
    ans1 = r1["answer"].lower()
    mft1_pass = (
        r1["contract_valid"]
        and r1["status"] == "answered"
        and "10.15" in ans1
        and "9.12" in ans1
        and any(c.startswith("arXiv:2412.20185") for c in r1["cited_chunk_ids"])
    )
    results.append(
        {
            "test_id": "BH-1",
            "type": "MFT",
            "name": "Minimum Functionality: DecDEC 3-bit perplexity",
            "passed": mft1_pass,
            "query": r1["query"],
            "status": r1["status"],
            "cited_chunk_ids": r1["cited_chunk_ids"],
            "details": "Expected '10.15', '9.12', and valid citation to arXiv:2412.20185.",
            "answer_preview": r1["answer"][:260],
        }
    )

    # --- MFT-2: Minimum Functionality (exact numeric accuracy of Forward Osmosis GPR) ---
    print("[behavioral] BH-2 (MFT): Forward Osmosis hybrid GPR MAPE & R2...")
    r2 = pipeline.answer(
        "What MAPE and R2 test accuracy does the hybrid physics and GPR forward osmosis water flux model achieve?",
        top_k=top_k,
        mode="hybrid",
    )
    ans2 = r2["answer"].lower()
    mft2_pass = (
        r2["contract_valid"]
        and r2["status"] == "answered"
        and "0.26" in ans2
        and "0.999" in ans2
        and "arXiv:2512.10457#chunk_0" in r2["cited_chunk_ids"]
    )
    results.append(
        {
            "test_id": "BH-2",
            "type": "MFT",
            "name": "Minimum Functionality: Forward Osmosis MAPE/R2",
            "passed": mft2_pass,
            "query": r2["query"],
            "status": r2["status"],
            "cited_chunk_ids": r2["cited_chunk_ids"],
            "details": "Expected '0.26', '0.999', and valid citation to arXiv:2512.10457#chunk_0.",
            "answer_preview": r2["answer"][:260],
        }
    )

    # --- INV-1: Invariance to semantic paraphrasing (HGMEM) ---
    print("[behavioral] BH-3 (INV): Paraphrase invariance on HGMEM...")
    r3a = pipeline.answer(
        "How does HGMEM hypergraph-based working memory improve multi-step RAG?",
        top_k=top_k,
        mode="hybrid",
    )
    r3b = pipeline.answer(
        "In what way does HGMem use hypergraphs inside working memory to strengthen multi-step retrieval-augmented generation?",
        top_k=top_k,
        mode="hybrid",
    )
    cit3a, cit3b = set(r3a["cited_chunk_ids"]), set(r3b["cited_chunk_ids"])
    inv1_pass = (
        r3a["contract_valid"]
        and r3b["contract_valid"]
        and "arXiv:2512.23959#chunk_0" in cit3a
        and "arXiv:2512.23959#chunk_0" in cit3b
        and "hypergraph" in r3a["answer"].lower()
        and "hypergraph" in r3b["answer"].lower()
    )
    results.append(
        {
            "test_id": "BH-3",
            "type": "INV",
            "name": "Invariance: Paraphrase stability on HGMEM",
            "passed": inv1_pass,
            "query_a": r3a["query"],
            "query_b": r3b["query"],
            "cited_a": sorted(cit3a),
            "cited_b": sorted(cit3b),
            "citation_jaccard": round(jaccard_similarity(cit3a, cit3b), 4),
            "details": "Both paraphrases must cite arXiv:2512.23959#chunk_0 and mention hypergraph memory.",
        }
    )

    # --- INV-2: Invariance to casing, punctuation & polite filler (GNN unlearning) ---
    print("[behavioral] BH-4 (INV): Surface perturbation invariance on GNN unlearning...")
    r4a = pipeline.answer(
        "Which explainability metrics verify graph neural network unlearning under GDPR?",
        top_k=top_k,
        mode="hybrid",
    )
    r4b = pipeline.answer(
        "HELLO!! Could you please explain: WHICH EXPLAINABILITY METRICS VERIFY GRAPH NEURAL NETWORK UNLEARNING UNDER GDPR??",
        top_k=top_k,
        mode="hybrid",
    )
    cit4a, cit4b = set(r4a["cited_chunk_ids"]), set(r4b["cited_chunk_ids"])
    ret4a = {ch["chunk_id"] for ch in r4a["retrieved_chunks"]}
    ret4b = {ch["chunk_id"] for ch in r4b["retrieved_chunks"]}
    inv2_pass = (
        r4a["contract_valid"]
        and r4b["contract_valid"]
        and "arXiv:2512.07450#chunk_0" in cit4a
        and "arXiv:2512.07450#chunk_0" in cit4b
    )
    results.append(
        {
            "test_id": "BH-4",
            "type": "INV",
            "name": "Invariance: Casing & polite noise on GNN unlearning",
            "passed": inv2_pass,
            "query_a": r4a["query"],
            "query_b": r4b["query"],
            "cited_a": sorted(cit4a),
            "cited_b": sorted(cit4b),
            "top5_jaccard": round(jaccard_similarity(ret4a, ret4b), 4),
            "citation_jaccard": round(jaccard_similarity(cit4a, cit4b), 4),
            "details": "Both variants must preserve citation to arXiv:2512.07450#chunk_0 despite uppercase & filler.",
        }
    )

    # --- DIR-1: Directional Expectation (DecDEC 3-bit -> CodeGEMM 2-bit speedup) ---
    print("[behavioral] BH-5 (DIR): Directional shift DecDEC -> CodeGEMM...")
    r5a = pipeline.answer(
        "How does DecDEC reduce quantization error for 3-bit Llama-3-8B inference?",
        top_k=top_k,
        mode="hybrid",
    )
    r5b = pipeline.answer(
        "How does CodeGEMM accelerate 2-bit quantized Llama-3 inference using a Psumbook?",
        top_k=top_k,
        mode="hybrid",
    )
    top1_5a = r5a["retrieved_chunks"][0]["chunk_id"]
    top1_5b = r5b["retrieved_chunks"][0]["chunk_id"]
    dir1_pass = (
        top1_5a.startswith("arXiv:2412.20185")
        and top1_5b == "arXiv:2512.17970#chunk_0"
        and any(c.startswith("arXiv:2412.20185") for c in r5a["cited_chunk_ids"])
        and "arXiv:2512.17970#chunk_0" in r5b["cited_chunk_ids"]
        and ("psumbook" in r5b["answer"].lower() or "1.83" in r5b["answer"].lower() or "8.93" in r5b["answer"].lower())
    )
    results.append(
        {
            "test_id": "BH-5",
            "type": "DIR",
            "name": "Directional Expectation: DecDEC (3-bit) -> CodeGEMM (2-bit)",
            "passed": dir1_pass,
            "query_a": r5a["query"],
            "query_b": r5b["query"],
            "top1_a": top1_5a,
            "top1_b": top1_5b,
            "cited_a": r5a["cited_chunk_ids"],
            "cited_b": r5b["cited_chunk_ids"],
            "details": "Shifting method name must switch Top-1 and cited chunk from DecDEC (2412.20185) to CodeGEMM (2512.17970).",
        }
    )

    # --- DIR-2: Directional Expectation (LaLoRA Laplace -> Merge before Forget orthogonal) ---
    print("[behavioral] BH-6 (DIR): Directional shift LaLoRA -> Merge before Forget...")
    r6a = pipeline.answer(
        "How does LaLoRA apply Laplace approximation to mitigate forgetting in LoRA?",
        top_k=top_k,
        mode="hybrid",
    )
    r6b = pipeline.answer(
        "How does Merge before Forget use orthogonal basis initialization and continual merging in LoRA?",
        top_k=top_k,
        mode="hybrid",
    )
    top1_6a = r6a["retrieved_chunks"][0]["chunk_id"]
    top1_6b = r6b["retrieved_chunks"][0]["chunk_id"]
    dir2_pass = (
        top1_6a == "arXiv:2512.17720#chunk_0"
        and top1_6b == "arXiv:2512.23017#chunk_0"
        and "arXiv:2512.17720#chunk_0" in r6a["cited_chunk_ids"]
        and "arXiv:2512.23017#chunk_0" in r6b["cited_chunk_ids"]
        and "laplace" in r6a["answer"].lower()
        and ("orthogonal" in r6b["answer"].lower() or "merg" in r6b["answer"].lower())
    )
    results.append(
        {
            "test_id": "BH-6",
            "type": "DIR",
            "name": "Directional Expectation: LaLoRA -> Merge before Forget",
            "passed": dir2_pass,
            "query_a": r6a["query"],
            "query_b": r6b["query"],
            "top1_a": top1_6a,
            "top1_b": top1_6b,
            "cited_a": r6a["cited_chunk_ids"],
            "cited_b": r6b["cited_chunk_ids"],
            "details": "Shifting query must switch Top-1 and cited source from LaLoRA (2512.17720) to Merge before Forget (2512.23017).",
        }
    )

    passed_count = sum(1 for r in results if r["passed"])
    return {
        "total_tests": len(results),
        "passed": passed_count,
        "pass_rate": round(passed_count / len(results), 4),
        "types_covered": ["MFT", "INV", "DIR"],
        "tests": results,
    }


METAMORPHIC_PARAPHRASE_PAIRS: list[dict[str, Any]] = [
    {
        "pair_id": "mp1",
        "topic": "llm_quantization",
        "relevant_chunk_ids": ["arXiv:2412.20185#chunk_1", "arXiv:2412.20185#chunk_0"],
        "original": "What inference perplexity improvement does DecDEC achieve for 3-bit Llama-3-8B quantization on mobile GPUs?",
        "paraphrase": "How much does DecDEC lower perplexity when running a 3-bit quantized Llama-3-8B-Instruct model on an RTX 4050 mobile GPU?",
    },
    {
        "pair_id": "mp2",
        "topic": "gnn_unlearning",
        "relevant_chunk_ids": ["arXiv:2512.07450#chunk_0"],
        "original": "How can explainability metrics verify whether graph neural network unlearning actually erased targeted data under GDPR?",
        "paraphrase": "Which explanation-based metrics provide transparent proof that a GNN genuinely forgot deleted private data for GDPR compliance?",
    },
    {
        "pair_id": "mp3",
        "topic": "physics_informed_ml",
        "relevant_chunk_ids": ["arXiv:2512.10457#chunk_0"],
        "original": "How does a hybrid physics and Gaussian process regression surrogate decompose epistemic and aleatoric uncertainty for forward osmosis water flux?",
        "paraphrase": "How are model and input uncertainties separately quantified by the hybrid physics-GPR water flux model for forward osmosis membranes?",
    },
    {
        "pair_id": "mp4",
        "topic": "multi_step_rag",
        "relevant_chunk_ids": ["arXiv:2512.23959#chunk_0"],
        "original": "How does hypergraph-based working memory enhance multi-step RAG for long-context complex relational reasoning?",
        "paraphrase": "Why does representing working memory as a dynamic hypergraph in HGMem improve long-context multi-hop retrieval-augmented generation?",
    },
    {
        "pair_id": "mp5",
        "topic": "hardware_quantization",
        "relevant_chunk_ids": ["arXiv:2512.24713#chunk_0"],
        "original": "How does FPGA hardware co-design accelerate N:M sparse and quantized large language model inference?",
        "paraphrase": "What memory savings and speedups does combining 2:4 structured pruning, 4-bit quantization, and a systolic-array FPGA accelerator achieve for LLM inference?",
    },
    {
        "pair_id": "mp6",
        "topic": "federated_learning",
        "relevant_chunk_ids": ["arXiv:2501.00170#chunk_0"],
        "original": "How can client training workload be reduced on IoT edge devices in federated learning using partial training and entropy selection?",
        "paraphrase": "How does FedFT-EDS cut on-device federated learning cost on resource-constrained IoT nodes via partial fine-tuning and entropy-guided instance selection?",
    },
]


def run_metamorphic_tests(pipeline: RAGPipeline, top_k: int = 5) -> dict[str, Any]:
    """Execute 3 Metamorphic Relations (Chen et al., 1998; Murphy et al., 2008)."""
    pair_records: list[dict[str, Any]] = []

    for p in METAMORPHIC_PARAPHRASE_PAIRS:
        print(f"[metamorphic] Paraphrase pair {p['pair_id']} ({p['topic']})...")
        rel_set = set(p["relevant_chunk_ids"])
        res_orig = pipeline.answer(p["original"], top_k=top_k, mode="hybrid")
        res_para = pipeline.answer(p["paraphrase"], top_k=top_k, mode="hybrid")

        ret_orig = [ch["chunk_id"] for ch in res_orig["retrieved_chunks"]]
        ret_para = [ch["chunk_id"] for ch in res_para["retrieved_chunks"]]
        cit_orig = set(res_orig["cited_chunk_ids"])
        cit_para = set(res_para["cited_chunk_ids"])

        r5_orig = 1.0 if any(c in rel_set for c in ret_orig[:top_k]) else 0.0
        r5_para = 1.0 if any(c in rel_set for c in ret_para[:top_k]) else 0.0

        cit_inter = sorted(cit_orig & cit_para)
        cit_jacc = jaccard_similarity(cit_orig, cit_para)
        ret_jacc = jaccard_similarity(set(ret_orig), set(ret_para))

        pair_records.append(
            {
                "pair_id": p["pair_id"],
                "topic": p["topic"],
                "original_query": p["original"],
                "paraphrase_query": p["paraphrase"],
                "recall5_original": r5_orig,
                "recall5_paraphrase": r5_para,
                "recall5_invariant": r5_orig == r5_para,
                "top5_jaccard": round(ret_jacc, 4),
                "cited_original": sorted(cit_orig),
                "cited_paraphrase": sorted(cit_para),
                "cited_intersection": cit_inter,
                "has_nonempty_citation_overlap": len(cit_inter) > 0,
                "citation_jaccard": round(cit_jacc, 4),
                "both_contract_valid": bool(res_orig["contract_valid"] and res_para["contract_valid"]),
            }
        )

    # MT-1: Recall@5 Invariance under paraphrasing
    mt1_rate = sum(1 for x in pair_records if x["recall5_invariant"]) / len(pair_records)
    # MT-2: Citation set intersection & Jaccard under paraphrasing
    mt2_nonempty_rate = sum(1 for x in pair_records if x["has_nonempty_citation_overlap"]) / len(pair_records)
    mt2_mean_cit_jaccard = sum(x["citation_jaccard"] for x in pair_records) / len(pair_records)
    mt2_mean_top5_jaccard = sum(x["top5_jaccard"] for x in pair_records) / len(pair_records)

    # MT-3: Conversational framing invariance on 4 pairs
    framing_records: list[dict[str, Any]] = []
    for p in METAMORPHIC_PARAPHRASE_PAIRS[:4]:
        print(f"[metamorphic] Framing invariance {p['pair_id']}...")
        framed_q = f"Hello assistant, based strictly on the arXiv papers in the corpus, could you briefly explain: {p['original']}"
        rel_set = set(p["relevant_chunk_ids"])
        # Reuse original cited/recall from pair_records
        orig_rec = next(x for x in pair_records if x["pair_id"] == p["pair_id"])
        res_framed = pipeline.answer(framed_q, top_k=top_k, mode="hybrid")
        ret_framed = [ch["chunk_id"] for ch in res_framed["retrieved_chunks"]]
        cit_framed = set(res_framed["cited_chunk_ids"])
        cit_orig = set(orig_rec["cited_original"])
        r5_framed = 1.0 if any(c in rel_set for c in ret_framed[:top_k]) else 0.0
        inter = sorted(cit_orig & cit_framed)
        framing_records.append(
            {
                "pair_id": p["pair_id"],
                "framed_query": framed_q,
                "recall5_original": orig_rec["recall5_original"],
                "recall5_framed": r5_framed,
                "recall5_invariant": orig_rec["recall5_original"] == r5_framed,
                "cited_original": orig_rec["cited_original"],
                "cited_framed": sorted(cit_framed),
                "cited_intersection": inter,
                "citation_jaccard": round(jaccard_similarity(cit_orig, cit_framed), 4),
                "contract_valid": res_framed["contract_valid"],
                "invariant_pass": bool(
                    orig_rec["recall5_original"] == r5_framed
                    and len(inter) > 0
                    and res_framed["contract_valid"]
                ),
            }
        )
    mt3_rate = sum(1 for x in framing_records if x["invariant_pass"]) / len(framing_records)

    return {
        "summary": {
            "mt1_recall5_paraphrase_invariance_rate": round(mt1_rate, 4),
            "mt2_citation_nonempty_overlap_rate": round(mt2_nonempty_rate, 4),
            "mt2_mean_citation_jaccard": round(mt2_mean_cit_jaccard, 4),
            "mt2_mean_top5_jaccard": round(mt2_mean_top5_jaccard, 4),
            "mt3_framing_invariance_rate": round(mt3_rate, 4),
        },
        "mt1_mt2_paraphrase_pairs": pair_records,
        "mt3_framing_pairs": framing_records,
    }
