"""Download arXiv cs.LG metadata and abstracts via the official arXiv Atom API.

Source: https://export.arxiv.org/api/query
Documentation: https://info.arxiv.org/help/api/index.html
Metadata License: CC0 1.0 Universal (Public Domain Dedication)
"""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests

ARXIV_API_URL = "https://export.arxiv.org/api/query"
ATOM_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "opensearch": "http://a9.com/-/spec/opensearch/1.1/",
}
USER_AGENT = "ArXiv-ML-RAG-Assistant/0.2.0 (Academic Course Project, NURE Kharkiv)"


def _extract_canonical_id(raw_id_url: str) -> tuple[str, str]:
    """Convert an arXiv entry URL like 'http://arxiv.org/abs/2405.12345v2'
    into canonical ('arXiv:2405.12345', 'v2')."""
    tail = raw_id_url.strip().rstrip("/").split("/")[-1]
    match = re.match(r"^(.+?)(v\d+)$", tail)
    if match:
        base_id, version = match.group(1), match.group(2)
    else:
        base_id, version = tail, "v1"
    return f"arXiv:{base_id}", version


def _parse_atom_feed(xml_text: str) -> tuple[int, list[dict[str, Any]]]:
    """Parse an arXiv Atom XML response into structured document dictionaries."""
    root = ET.fromstring(xml_text)
    total_el = root.find("opensearch:totalResults", ATOM_NS)
    total_results = int(total_el.text) if total_el is not None and total_el.text else 0

    records: list[dict[str, Any]] = []
    for entry in root.findall("atom:entry", ATOM_NS):
        raw_id = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
        if not raw_id:
            continue

        doc_id, version = _extract_canonical_id(raw_id)
        title = entry.findtext("atom:title", default="", namespaces=ATOM_NS) or ""
        abstract = entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or ""
        published = (entry.findtext("atom:published", default="", namespaces=ATOM_NS) or "").strip()
        updated = (entry.findtext("atom:updated", default="", namespaces=ATOM_NS) or "").strip()

        authors = [
            (author.findtext("atom:name", default="", namespaces=ATOM_NS) or "").strip()
            for author in entry.findall("atom:author", ATOM_NS)
        ]
        authors = [a for a in authors if a]

        primary_el = entry.find("arxiv:primary_category", ATOM_NS)
        primary_category = primary_el.attrib.get("term", "") if primary_el is not None else ""

        categories = [
            cat.attrib.get("term", "")
            for cat in entry.findall("atom:category", ATOM_NS)
            if cat.attrib.get("term")
        ]

        year_match = re.match(r"^(\d{4})", published)
        year = int(year_match.group(1)) if year_match else None

        canonical_abs_url = f"https://arxiv.org/abs/{doc_id.removeprefix('arXiv:')}"

        records.append(
            {
                "doc_id": doc_id,
                "version": version,
                "title": title,
                "abstract": abstract,
                "authors": authors,
                "primary_category": primary_category,
                "categories": categories,
                "published": published,
                "updated": updated,
                "year": year,
                "url": canonical_abs_url,
                "source": "arXiv API",
                "license": "CC0-1.0",
            }
        )
    return total_results, records


def _fetch_batch(
    session: requests.Session,
    search_query: str,
    start: int,
    max_results: int,
    timeout: int = 60,
    max_retries: int = 5,
) -> tuple[int, list[dict[str, Any]]]:
    """Fetch a single paginated batch from the arXiv API with retry/backoff."""
    params = {
        "search_query": search_query,
        "start": start,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = session.get(ARXIV_API_URL, params=params, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                wait = min(30.0, 4.0 * attempt)
                print(
                    f"  [retry {attempt}/{max_retries}] HTTP {resp.status_code}; "
                    f"waiting {wait:.1f}s...",
                    flush=True,
                )
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return _parse_atom_feed(resp.text)
        except (requests.RequestException, ET.ParseError) as exc:
            last_error = exc
            wait = min(30.0, 4.0 * attempt)
            print(
                f"  [retry {attempt}/{max_retries}] Error: {exc}; waiting {wait:.1f}s...",
                flush=True,
            )
            time.sleep(wait)
    raise RuntimeError(f"Failed to fetch arXiv batch start={start}: {last_error}")


def download_arxiv_corpus(
    output_path: Path,
    category: str = "cs.LG",
    year_range: tuple[int, int] = (2024, 2025),
    max_documents: int = 5000,
    batch_size: int = 500,
    request_delay: float = 3.1,
    primary_category_only: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Download up to `max_documents` arXiv records balanced across `year_range`.

    If `output_path` already exists and `force` is False, skips downloading and
    returns metadata about the existing raw JSONL file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not force:
        existing_count = sum(1 for _ in output_path.open("r", encoding="utf-8"))
        if existing_count > 0:
            print(
                f"[download] Using cached raw corpus: {output_path} ({existing_count} docs)",
                flush=True,
            )
            return {
                "cached": True,
                "output_path": str(output_path),
                "downloaded_docs": existing_count,
                "category": category,
                "year_range": list(year_range),
            }

    years = list(range(int(year_range[0]), int(year_range[1]) + 1))
    base_quota = max_documents // len(years)
    remainder = max_documents % len(years)
    year_quotas = {
        y: base_quota + (1 if idx < remainder else 0)
        for idx, y in enumerate(years)
    }

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})

    collected: list[dict[str, Any]] = []
    api_totals_by_year: dict[int, int] = {}

    print(
        f"[download] Starting arXiv download: category={category}, "
        f"years={years}, target={max_documents}, quotas={year_quotas}",
        flush=True,
    )

    for year in years:
        quota = year_quotas[year]
        query = (
            f"cat:{category} AND "
            f"submittedDate:[{year}01010000 TO {year}12312359]"
        )
        year_records: list[dict[str, Any]] = []
        start = 0

        while len(year_records) < quota:
            remaining = quota - len(year_records)
            fetch_n = min(batch_size, remaining if not primary_category_only else batch_size)
            print(
                f"  [year={year}] Requesting start={start}, max_results={fetch_n} "
                f"(collected {len(year_records)}/{quota})...",
                flush=True,
            )
            total_avail, batch = _fetch_batch(session, query, start=start, max_results=fetch_n)
            api_totals_by_year[year] = total_avail
            if not batch:
                print(f"  [year={year}] No more entries returned by API.", flush=True)
                break

            for rec in batch:
                if primary_category_only and rec.get("primary_category") != category:
                    continue
                year_records.append(rec)
                if len(year_records) >= quota:
                    break

            start += len(batch)
            if len(year_records) < quota:
                time.sleep(request_delay)

        print(
            f"  [year={year}] Collected {len(year_records)} records "
            f"(API total available: {api_totals_by_year.get(year, 0)})",
            flush=True,
        )
        collected.extend(year_records)
        if year != years[-1]:
            time.sleep(request_delay)

    with output_path.open("w", encoding="utf-8") as fh:
        for rec in collected:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"[download] Saved {len(collected)} raw records to {output_path}",
        flush=True,
    )
    return {
        "cached": False,
        "output_path": str(output_path),
        "downloaded_docs": len(collected),
        "category": category,
        "year_range": list(year_range),
        "api_totals_by_year": api_totals_by_year,
    }
