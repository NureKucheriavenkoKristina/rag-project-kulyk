"""Text cleaning and normalization pipeline for arXiv abstracts (Lab 2, Task 2).

Performs:
1. UTF-8 normalization (invalid byte replacement, BOM/control-char stripping, Unicode NFC).
2. Safe HTML markup & entity removal (preserving mathematical inequalities like 'x < y').
3. Whitespace normalization (collapsing line breaks, tabs, and repeated spaces).
4. Deduplication by canonical document ID (`doc_id`).
5. Minimum length filtering (< 100 characters).
6. Deterministic random sampling of 10 cleaned documents for manual QA inspection.
"""

from __future__ import annotations

import html
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

# Control characters excluding standard whitespace (\t, \n, \r)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ufeff]")

# Matches genuine HTML/XML tags (e.g., <p>, <i>, <br/>, <a href="...">, </span>)
# while avoiding mathematical inequalities like "x < y" or "p < 0.05".
_HTML_TAG_RE = re.compile(
    r"</?[a-zA-Z][a-zA-Z0-9-]*(?:\s+[^<>]*?)?/?>",
    flags=re.DOTALL,
)

# Matches HTML entities like &amp;, &lt;, &#39;, &nbsp;
_HTML_ENTITY_RE = re.compile(r"&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z][a-zA-Z0-9]+);")

# Collapses any sequence of whitespace (including newlines and tabs) to a single space
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_utf8(text: str, form: str = "NFC") -> tuple[str, bool]:
    """Ensure valid UTF-8, remove control/BOM characters, and apply Unicode normalization."""
    safe_utf8 = text.encode("utf-8", errors="replace").decode("utf-8")
    no_ctrl = _CONTROL_CHARS_RE.sub("", safe_utf8)
    normalized = unicodedata.normalize(form, no_ctrl)
    changed = normalized != text
    return normalized, changed


def strip_html_markup(text: str) -> tuple[str, bool]:
    """Remove HTML tags via BeautifulSoup and decode HTML entities safely.

    Only invokes BeautifulSoup when genuine HTML tags are detected so that
    mathematical expressions like 'a < b and c > d' are never truncated.
    """
    had_html = False
    result = text

    if _HTML_TAG_RE.search(result):
        had_html = True
        soup = BeautifulSoup(result, "html.parser")
        # Remove script/style contents completely if ever present
        for tag in soup(["script", "style"]):
            tag.decompose()
        result = soup.get_text(separator=" ")
        # Second pass regex in case malformed tag fragments remain
        result = _HTML_TAG_RE.sub(" ", result)

    if _HTML_ENTITY_RE.search(result):
        unescaped = html.unescape(result)
        if unescaped != result:
            had_html = True
            result = unescaped

    return result, had_html


def normalize_whitespace(text: str) -> str:
    """Collapse newlines, tabs, and repeated whitespace into single spaces."""
    return _WHITESPACE_RE.sub(" ", text).strip()


def clean_text(
    text: str,
    unicode_form: str = "NFC",
    do_strip_html: bool = True,
    do_normalize_ws: bool = True,
) -> tuple[str, dict[str, bool]]:
    """Run all cleaning steps on a single text field and return flags of modifications."""
    cleaned, utf8_changed = normalize_utf8(text, form=unicode_form)

    html_changed = False
    if do_strip_html:
        cleaned, html_changed = strip_html_markup(cleaned)

    ws_before = cleaned
    if do_normalize_ws:
        cleaned = normalize_whitespace(cleaned)
    ws_changed = cleaned != ws_before

    return cleaned, {
        "utf8_changed": utf8_changed,
        "html_changed": html_changed,
        "ws_changed": ws_changed,
    }


def build_document_text(title: str, abstract: str) -> str:
    """Combine cleaned title and abstract into a single natural text block."""
    if not title:
        return abstract
    if not abstract:
        return title
    if title[-1] in ".?!":
        return f"{title} {abstract}"
    return f"{title}. {abstract}"


def clean_corpus(
    raw_path: Path,
    cleaned_path: Path,
    sample_path: Path | None = None,
    min_chars: int = 100,
    unicode_form: str = "NFC",
    do_strip_html: bool = True,
    do_normalize_ws: bool = True,
    deduplicate: bool = True,
    sample_size: int = 10,
    sample_seed: int = 42,
) -> dict[str, Any]:
    """Clean raw JSONL corpus, save cleaned JSONL, and export manual inspection sample."""
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)

    raw_docs: list[dict[str, Any]] = []
    with raw_path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if line:
                raw_docs.append(json.loads(line))

    seen_ids: set[str] = set()
    cleaned_docs: list[dict[str, Any]] = []
    raw_by_id: dict[str, dict[str, Any]] = {}

    stats = {
        "raw_doc_count": len(raw_docs),
        "duplicates_removed": 0,
        "filtered_short_docs": 0,
        "docs_with_utf8_normalized": 0,
        "docs_with_html_cleaned": 0,
        "docs_with_whitespace_cleaned": 0,
        "cleaned_doc_count": 0,
        "raw_total_chars": 0,
        "cleaned_total_chars": 0,
        "raw_total_words": 0,
        "cleaned_total_words": 0,
        "min_chars_threshold": min_chars,
    }

    for rec in raw_docs:
        doc_id = str(rec.get("doc_id", "")).strip()
        raw_title = str(rec.get("title", ""))
        raw_abstract = str(rec.get("abstract", ""))
        raw_combined = f"{raw_title}\n\n{raw_abstract}"

        stats["raw_total_chars"] += len(raw_combined)
        stats["raw_total_words"] += len(raw_combined.split())

        if deduplicate and doc_id in seen_ids:
            stats["duplicates_removed"] += 1
            continue
        seen_ids.add(doc_id)

        c_title, t_flags = clean_text(
            raw_title,
            unicode_form=unicode_form,
            do_strip_html=do_strip_html,
            do_normalize_ws=do_normalize_ws,
        )
        c_abstract, a_flags = clean_text(
            raw_abstract,
            unicode_form=unicode_form,
            do_strip_html=do_strip_html,
            do_normalize_ws=do_normalize_ws,
        )

        if t_flags["utf8_changed"] or a_flags["utf8_changed"]:
            stats["docs_with_utf8_normalized"] += 1
        if t_flags["html_changed"] or a_flags["html_changed"]:
            stats["docs_with_html_cleaned"] += 1
        if t_flags["ws_changed"] or a_flags["ws_changed"]:
            stats["docs_with_whitespace_cleaned"] += 1

        combined_text = build_document_text(c_title, c_abstract)

        if len(combined_text) < min_chars or len(c_abstract) < min_chars:
            stats["filtered_short_docs"] += 1
            continue

        cleaned_rec = {
            "doc_id": doc_id,
            "version": rec.get("version", "v1"),
            "title": c_title,
            "abstract": c_abstract,
            "text": combined_text,
            "char_count": len(combined_text),
            "word_count": len(combined_text.split()),
            "authors": rec.get("authors", []),
            "primary_category": rec.get("primary_category", ""),
            "categories": rec.get("categories", []),
            "published": rec.get("published", ""),
            "year": rec.get("year"),
            "url": rec.get("url", ""),
            "license": rec.get("license", "CC0-1.0"),
        }
        cleaned_docs.append(cleaned_rec)
        raw_by_id[doc_id] = {
            "raw_title": raw_title,
            "raw_abstract": raw_abstract,
            "raw_char_count": len(raw_combined),
        }
        stats["cleaned_total_chars"] += cleaned_rec["char_count"]
        stats["cleaned_total_words"] += cleaned_rec["word_count"]

    stats["cleaned_doc_count"] = len(cleaned_docs)

    with cleaned_path.open("w", encoding="utf-8") as fh:
        for doc in cleaned_docs:
            fh.write(json.dumps(doc, ensure_ascii=False) + "\n")

    if sample_path is not None and cleaned_docs:
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        rng = random.Random(sample_seed)
        k = min(sample_size, len(cleaned_docs))
        sampled = rng.sample(cleaned_docs, k)
        sample_payload = []
        for idx, doc in enumerate(sampled, start=1):
            raw_info = raw_by_id[doc["doc_id"]]
            sample_payload.append(
                {
                    "sample_no": idx,
                    "doc_id": doc["doc_id"],
                    "year": doc["year"],
                    "primary_category": doc["primary_category"],
                    "raw_char_count": raw_info["raw_char_count"],
                    "cleaned_char_count": doc["char_count"],
                    "cleaned_word_count": doc["word_count"],
                    "raw_title": raw_info["raw_title"],
                    "cleaned_title": doc["title"],
                    "raw_abstract": raw_info["raw_abstract"],
                    "cleaned_abstract": doc["abstract"],
                }
            )
        with sample_path.open("w", encoding="utf-8") as fh:
            json.dump(sample_payload, fh, ensure_ascii=False, indent=2)

    print(
        f"[clean] Raw: {stats['raw_doc_count']} -> Cleaned: {stats['cleaned_doc_count']} "
        f"(duplicates={stats['duplicates_removed']}, short={stats['filtered_short_docs']}, "
        f"html_cleaned={stats['docs_with_html_cleaned']})",
        flush=True,
    )
    return stats
