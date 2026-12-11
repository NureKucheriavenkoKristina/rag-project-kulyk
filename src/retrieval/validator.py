"""Output interface contract and citation validator for the RAG system (Lab 4, Task 5).

Enforces the minimal deterministic contract between LLM output and application code:
1. Parses cited source identifiers ([1], [1, 2], [arXiv:XXXX.XXXXX#chunk_Y]).
2. Verifies that EVERY cited identifier belongs to the currently retrieved chunks.
3. Distinguishes valid grounded answers, valid abstentions (insufficient context),
   and contract violations (hallucinated citations or missing citations).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

# Matches bracketed index citations like [1], [2], [1, 3], [1; 2], [Source 1]
_BRACKET_NUM_BLOCK_RE = re.compile(
    r"\[(?:sources?\s*)?(\d+(?:\s*[,;]\s*\d+)*)\]",
    flags=re.IGNORECASE,
)

# Matches explicit arXiv chunk IDs like arXiv:2501.00365#chunk_0 or [arXiv:2501.00365#chunk_0]
_ARXIV_CHUNK_RE = re.compile(r"arXiv:\d{4}\.\d{4,5}#chunk_\d+", flags=re.IGNORECASE)

# Markers indicating the model properly abstained due to insufficient context
_ABSTENTION_PATTERNS = [
    re.compile(r"\bINSUFFICIENT_CONTEXT\b", flags=re.IGNORECASE),
    re.compile(r"cannot answer this question based on the provided", flags=re.IGNORECASE),
    re.compile(r"do not contain (?:enough|sufficient) information", flags=re.IGNORECASE),
    re.compile(r"does not contain (?:enough|sufficient) information", flags=re.IGNORECASE),
    re.compile(r"not (?:mentioned|covered|present|found) in the provided (?:context|sources|excerpts|documents)", flags=re.IGNORECASE),
    re.compile(r"no relevant information in the provided", flags=re.IGNORECASE),
    re.compile(r"недостатньо (?:контексту|інформації|даних)", flags=re.IGNORECASE),
]


@dataclass
class ValidationResult:
    is_valid: bool
    status: str  # "answered" | "abstained" | "invalid"
    cited_indices: list[int]
    cited_chunk_ids: list[str]
    invalid_citations: list[str]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_abstention(response_text: str) -> bool:
    """Return True if the model explicitly refused to answer due to insufficient context."""
    text = response_text.strip()
    if not text:
        return False
    return any(pat.search(text) for pat in _ABSTENTION_PATTERNS)


def parse_citations(
    response_text: str,
    retrieved_chunks: list[dict[str, Any]],
) -> tuple[list[int], list[str], list[str]]:
    """Extract numeric and chunk-ID citations and separate valid vs invalid identifiers.

    Returns:
        (valid_indices_1based, valid_chunk_ids, invalid_citations)
    """
    n_chunks = len(retrieved_chunks)
    index_to_cid = {idx: ch["chunk_id"] for idx, ch in enumerate(retrieved_chunks, start=1)}
    cid_lower_to_canonical = {ch["chunk_id"].lower(): ch["chunk_id"] for ch in retrieved_chunks}
    cid_to_index = {ch["chunk_id"]: idx for idx, ch in enumerate(retrieved_chunks, start=1)}

    valid_indices: list[int] = []
    valid_chunk_ids: list[str] = []
    invalid_citations: list[str] = []

    def _add_valid(idx: int, cid: str) -> None:
        if idx not in valid_indices:
            valid_indices.append(idx)
        if cid not in valid_chunk_ids:
            valid_chunk_ids.append(cid)

    # 1. Numeric citations like [1], [1, 3], [Source 2]
    for block_match in _BRACKET_NUM_BLOCK_RE.finditer(response_text):
        nums = [int(n.strip()) for n in re.split(r"[,;]", block_match.group(1)) if n.strip().isdigit()]
        for num in nums:
            if 1 <= num <= n_chunks:
                _add_valid(num, index_to_cid[num])
            else:
                tag = f"[{num}]"
                if tag not in invalid_citations:
                    invalid_citations.append(tag)

    # 2. Direct chunk ID citations like [arXiv:2501.00365#chunk_0]
    for cid_match in _ARXIV_CHUNK_RE.finditer(response_text):
        raw_cid = cid_match.group(0)
        canonical = cid_lower_to_canonical.get(raw_cid.lower())
        if canonical is not None:
            _add_valid(cid_to_index[canonical], canonical)
        else:
            if raw_cid not in invalid_citations:
                invalid_citations.append(raw_cid)

    return valid_indices, valid_chunk_ids, invalid_citations


def validate_contract(
    response_text: str,
    retrieved_chunks: list[dict[str, Any]],
    require_citation: bool = True,
) -> ValidationResult:
    """Validate LLM response against the RAG citation & abstention interface contract."""
    cleaned = response_text.strip()
    if not cleaned:
        return ValidationResult(
            is_valid=False,
            status="invalid",
            cited_indices=[],
            cited_chunk_ids=[],
            invalid_citations=[],
            reason="Empty model response.",
        )

    valid_indices, valid_cids, invalid_cits = parse_citations(cleaned, retrieved_chunks)
    is_abstain = detect_abstention(cleaned)

    if invalid_cits:
        return ValidationResult(
            is_valid=False,
            status="invalid",
            cited_indices=valid_indices,
            cited_chunk_ids=valid_cids,
            invalid_citations=invalid_cits,
            reason=f"Response cites identifier(s) not in retrieved chunks: {', '.join(invalid_cits)}.",
        )

    if is_abstain:
        return ValidationResult(
            is_valid=True,
            status="abstained",
            cited_indices=valid_indices,
            cited_chunk_ids=valid_cids,
            invalid_citations=[],
            reason="Model properly abstained due to insufficient context.",
        )

    if require_citation and not valid_cids:
        return ValidationResult(
            is_valid=False,
            status="invalid",
            cited_indices=[],
            cited_chunk_ids=[],
            invalid_citations=[],
            reason="Substantive answer contains no valid source citations.",
        )

    return ValidationResult(
        is_valid=True,
        status="answered",
        cited_indices=valid_indices,
        cited_chunk_ids=valid_cids,
        invalid_citations=[],
        reason=f"Contract satisfied with {len(valid_cids)} valid source citation(s).",
    )
