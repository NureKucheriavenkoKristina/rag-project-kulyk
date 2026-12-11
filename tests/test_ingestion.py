"""Unit tests for the Lab 2 data cleaning and chunking pipeline.

Compatible with both `python -m unittest discover` and `pytest`.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.ingestion.chunk import chunk_corpus, chunk_text_by_words, compute_chunk_uid
from src.ingestion.clean import clean_corpus, normalize_utf8, strip_html_markup


class TestIngestionPipeline(unittest.TestCase):
    def test_normalize_utf8_strips_bom_and_control_chars(self) -> None:
        raw = "\ufeffCafe\u0301\x00 learning\x07 model"
        cleaned, changed = normalize_utf8(raw, form="NFC")
        self.assertTrue(changed)
        self.assertNotIn("\ufeff", cleaned)
        self.assertNotIn("\x00", cleaned)
        self.assertNotIn("\x07", cleaned)
        self.assertIn("Café", cleaned)

    def test_strip_html_removes_tags_and_entities(self) -> None:
        raw = "<p>We propose <b>FastLoRA</b> &amp; evaluate on <i>ImageNet</i>.</p>"
        cleaned, had_html = strip_html_markup(raw)
        self.assertTrue(had_html)
        self.assertNotIn("<p>", cleaned)
        self.assertNotIn("<b>", cleaned)
        self.assertNotIn("&amp;", cleaned)
        self.assertIn("FastLoRA", cleaned)
        self.assertIn("&", cleaned)

    def test_strip_html_preserves_math_inequalities(self) -> None:
        raw = "We prove convergence for step size alpha < 0.05 and rank r > 8 under convex loss."
        cleaned, had_html = strip_html_markup(raw)
        self.assertFalse(had_html)
        self.assertIn("alpha < 0.05 and rank r > 8", cleaned)

    def test_clean_corpus_filters_short_and_duplicates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            raw_file = tmp_path / "raw.jsonl"
            cleaned_file = tmp_path / "cleaned.jsonl"
            sample_file = tmp_path / "sample.json"

            long_abstract = (
                "This paper investigates parameter-efficient fine-tuning of large language models "
                "under strict memory budgets and demonstrates improved generalization on standard benchmarks."
            )
            records = [
                {"doc_id": "arXiv:2501.00001", "title": "Paper One", "abstract": long_abstract, "year": 2025},
                {"doc_id": "arXiv:2501.00001", "title": "Paper One Dup", "abstract": long_abstract, "year": 2025},
                {"doc_id": "arXiv:2501.00002", "title": "Too Short", "abstract": "Withdrawn.", "year": 2025},
                {"doc_id": "arXiv:2501.00003", "title": "<b>HTML Paper</b>", "abstract": f"<p>{long_abstract}</p>", "year": 2024},
            ]
            raw_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

            stats = clean_corpus(
                raw_path=raw_file,
                cleaned_path=cleaned_file,
                sample_path=sample_file,
                min_chars=100,
                sample_size=2,
            )

            self.assertEqual(stats["raw_doc_count"], 4)
            self.assertEqual(stats["duplicates_removed"], 1)
            self.assertEqual(stats["filtered_short_docs"], 1)
            self.assertEqual(stats["cleaned_doc_count"], 2)
            self.assertEqual(stats["docs_with_html_cleaned"], 1)

            out_lines = [json.loads(line) for line in cleaned_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(out_lines), 2)
            self.assertEqual(out_lines[1]["title"], "HTML Paper")

    def test_chunk_text_overlap_and_coverage(self) -> None:
        words = [f"w{i}" for i in range(450)]
        text = " ".join(words)
        chunks = chunk_text_by_words(text, chunk_size=200, overlap_ratio=0.15)
        # step = 200 - 30 = 170 -> [0:200], [170:370], [340:450]
        self.assertEqual(len(chunks), 3)
        c0 = chunks[0].split()
        c1 = chunks[1].split()
        c2 = chunks[2].split()
        self.assertEqual(len(c0), 200)
        self.assertEqual(len(c1), 200)
        self.assertEqual(len(c2), 110)
        self.assertEqual(c0[-30:], c1[:30])
        self.assertEqual(c1[-30:], c2[:30])
        self.assertEqual(c2[-1], "w449")

    def test_chunk_corpus_metadata_and_stable_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cleaned_file = tmp_path / "cleaned.jsonl"
            chunks_file = tmp_path / "chunks.jsonl"
            text = " ".join(f"token{i}" for i in range(250))
            doc = {
                "doc_id": "arXiv:2405.12345",
                "title": "Sample Paper",
                "abstract": text,
                "text": text,
                "year": 2024,
                "published": "2024-05-01T00:00:00Z",
                "primary_category": "cs.LG",
                "categories": ["cs.LG"],
                "url": "https://arxiv.org/abs/2405.12345",
                "license": "CC0-1.0",
            }
            cleaned_file.write_text(json.dumps(doc) + "\n", encoding="utf-8")

            summary = chunk_corpus(cleaned_file, chunks_file, chunk_size=200, overlap_ratio=0.15)
            self.assertEqual(summary["total_chunks"], 2)
            rows = [json.loads(line) for line in chunks_file.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(rows[0]["chunk_id"], "arXiv:2405.12345#chunk_0")
            self.assertEqual(rows[1]["chunk_id"], "arXiv:2405.12345#chunk_1")
            self.assertEqual(rows[0]["chunk_index"], 0)
            self.assertEqual(rows[1]["chunk_index"], 1)
            self.assertEqual(rows[0]["doc_id"], "arXiv:2405.12345")
            self.assertEqual(rows[0]["chunk_uid"], compute_chunk_uid("arXiv:2405.12345", 0, rows[0]["text"]))


if __name__ == "__main__":
    unittest.main()
