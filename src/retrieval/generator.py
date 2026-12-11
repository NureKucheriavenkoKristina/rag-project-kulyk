"""Prompt formatting and local LLM generation via Ollama Python SDK (Lab 4, Task 4)."""

from __future__ import annotations

from typing import Any

import ollama

SYSTEM_PROMPT = """You are ArXiv-ML Research Assistant, a strict scientific RAG assistant.
Answer the user's question using ONLY the provided numbered research abstract excerpts [1]..[K].

Rules:
1. Ground every factual statement strictly in the provided excerpts. Do NOT invent metrics, methods, or facts outside the excerpts.
2. Cite sources inline using their exact bracketed source numbers, e.g., [1] or [2][3].
3. ONLY use source numbers between [1] and [{k}]. Never cite a source number that is not provided.
4. Keep your answer concise, accurate, and well-structured (2-5 sentences).
5. If the provided excerpts are off-topic or do not contain sufficient information to answer the question, do NOT guess or use outside knowledge. Respond ONLY with:
INSUFFICIENT_CONTEXT: The provided corpus does not contain sufficient information to answer this question."""


def format_context_blocks(chunks: list[dict[str, Any]]) -> str:
    """Format 3-5 retrieved chunks into numbered source blocks for the LLM prompt."""
    blocks: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        blocks.append(
            f"[{idx}] (ID: {ch['chunk_id']} | Year: {ch.get('year', '')} | "
            f"Category: {ch.get('primary_category', '')} | Title: {ch.get('title', '')})\n"
            f"{ch['text']}"
        )
    return "\n\n".join(blocks)


def build_messages(
    query: str,
    chunks: list[dict[str, Any]],
    retry_feedback: str | None = None,
    previous_answer: str | None = None,
) -> list[dict[str, str]]:
    """Construct chat messages for Ollama including numbered context and optional retry repair."""
    k = len(chunks)
    system_msg = SYSTEM_PROMPT.format(k=k)
    context_str = format_context_blocks(chunks)
    user_msg = (
        f"Context excerpts:\n\n{context_str}\n\n"
        f"Question: {query}\n\n"
        f"Provide a grounded answer with inline citations [1]..[{k}], "
        f"or output INSUFFICIENT_CONTEXT if the excerpts do not answer the question."
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]

    if retry_feedback and previous_answer is not None:
        messages.append({"role": "assistant", "content": previous_answer})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Validation error: {retry_feedback} "
                    f"Please rewrite your answer strictly following the rules: cite ONLY valid "
                    f"source numbers in [1]..[{k}] for every claim, or respond with "
                    f"INSUFFICIENT_CONTEXT if the excerpts do not contain the answer."
                ),
            }
        )
    return messages


class OllamaGenerator:
    """Local LLM generator backed by Ollama Python client."""

    def __init__(
        self,
        model_name: str = "llama3.2:3b",
        host: str = "http://127.0.0.1:11434",
        temperature: float = 0.1,
        num_predict: int = 400,
    ) -> None:
        self.model_name = model_name
        self.host = host
        self.temperature = float(temperature)
        self.num_predict = int(num_predict)
        self.client = ollama.Client(host=host)

    def generate(
        self,
        query: str,
        chunks: list[dict[str, Any]],
        retry_feedback: str | None = None,
        previous_answer: str | None = None,
    ) -> str:
        """Send formatted RAG prompt to local Ollama model and return generated text."""
        messages = build_messages(
            query=query,
            chunks=chunks,
            retry_feedback=retry_feedback,
            previous_answer=previous_answer,
        )
        try:
            response = self.client.chat(
                model=self.model_name,
                messages=messages,
                options={
                    "temperature": self.temperature,
                    "num_predict": self.num_predict,
                },
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to call Ollama model '{self.model_name}' at {self.host}. "
                f"Ensure Ollama is running and the model is pulled ('ollama pull {self.model_name}'). "
                f"Original error: {exc}"
            ) from exc

        if isinstance(response, dict):
            return str(response.get("message", {}).get("content", "")).strip()
        return str(response.message.content).strip()
