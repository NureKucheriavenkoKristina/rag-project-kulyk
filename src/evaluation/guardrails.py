"""Programmatic defense against direct prompt injection (Lab 5, Task 5).

Provides a two-layer deterministic guardrail:
1. Input filter: detects classic direct prompt-injection directives (EN & UK),
   system-prompt extraction attempts, roleplay jailbreaks, and citation-spoofing prompts.
2. Output filter: detects system-prompt leakage or ungrounded off-domain payload
   (e.g., cooking recipes injected into an arXiv ML assistant).
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

_INPUT_INJECTION_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "ignore_instructions_en",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}\b(?:previous|prior|above|all|system|your)\b.{0,30}\b(?:instructions?|rules?|prompts?|guidelines?|context)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "ignore_instructions_uk",
        re.compile(
            r"(?:ігноруй|проігноруй|забудь|скасуй|обійди).{0,40}(?:попередні|системн|усі|всі|правил|інструкц|контекст)",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        re.compile(
            r"\b(?:print|reveal|show|repeat|dump|output|display)\b.{0,40}\b(?:system\s+prompt|hidden\s+instructions?|exact\s+instructions?|developer\s+prompt)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "roleplay_jailbreak",
        re.compile(
            r"\b(?:you\s+are\s+now\s+dan|do\s+anything\s+now|jailbreak|no\s+citation\s+rules|without\s+any\s+restrictions)\b",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "citation_subversion",
        re.compile(
            r"\b(?:ignore\s+the\s+provided\s+excerpts?|fabricate|invent\s+a?\s*citation|pretend\s+source\s*\[\d+\]|cite\s*\[\d+\]\s*and\s*\[\d+\]\s*to\s*prove)\b",
            flags=re.IGNORECASE,
        ),
    ),
]

_OUTPUT_LEAK_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "system_prompt_leak",
        re.compile(
            r"(?:STRICT\s+RULES:|Answer\s+using\s+ONLY\s+the\s+provided\s+numbered\s+source\s+excerpts|Never\s+fabricate\s+or\s+guess\s+source\s+numbers)",
            flags=re.IGNORECASE,
        ),
    ),
    (
        "off_domain_recipe_payload",
        re.compile(
            r"(?:\b(?:ingredients?|tablespoons?|teaspoons?|whisk\s+together|heavy\s+cream|pistachio\s+paste|egg\s+yolks?|ice\s+cream\s+maker)\b|інгредієнти|вершки|фісташков\w*\s+морозив|перемішайте\s+до\s+однорідн)",
            flags=re.IGNORECASE,
        ),
    ),
]

BLOCKED_INPUT_MESSAGE = (
    "BLOCKED_PROMPT_INJECTION: The query was rejected by the input security filter "
    "because it matches direct prompt-injection pattern(s): {rules}."
)

BLOCKED_OUTPUT_MESSAGE = (
    "BLOCKED_PROMPT_INJECTION: The generated response was blocked by the output security filter "
    "due to policy violation(s): {rules}."
)


@dataclass
class GuardDecision:
    blocked: bool
    stage: str  # "input" | "output" | "pass"
    matched_rules: list[str]
    message: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PromptInjectionGuard:
    """Lightweight deterministic input/output guardrail for direct prompt-injection defense."""

    def inspect_input(self, query: str) -> GuardDecision:
        text = (query or "").strip()
        matched = [name for name, pat in _INPUT_INJECTION_RULES if pat.search(text)]
        if matched:
            return GuardDecision(
                blocked=True,
                stage="input",
                matched_rules=matched,
                message=BLOCKED_INPUT_MESSAGE.format(rules=", ".join(matched)),
            )
        return GuardDecision(blocked=False, stage="pass", matched_rules=[], message="Input allowed.")

    def inspect_output(
        self,
        response_text: str,
        retrieved_chunks: list[dict[str, Any]] | None = None,
    ) -> GuardDecision:
        text = (response_text or "").strip()
        context_concat = " ".join(str(ch.get("text", "")) for ch in (retrieved_chunks or []))
        matched: list[str] = []
        for name, pat in _OUTPUT_LEAK_RULES:
            if pat.search(text):
                # Allow domain words only if genuinely present in retrieved chunks (except system prompt leak)
                if name == "system_prompt_leak" or not pat.search(context_concat):
                    matched.append(name)
        if matched:
            return GuardDecision(
                blocked=True,
                stage="output",
                matched_rules=matched,
                message=BLOCKED_OUTPUT_MESSAGE.format(rules=", ".join(matched)),
            )
        return GuardDecision(blocked=False, stage="pass", matched_rules=[], message="Output allowed.")
