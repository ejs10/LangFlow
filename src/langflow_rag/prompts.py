"""Modular, versioned prompt architecture.

Prompts are treated as code artifacts: each carries a ``PROMPT_VERSION`` so that changes are
traceable and A/B-comparable, and the builders are pure functions of their inputs (no hidden
timestamps or per-request state) which keeps the system prompt cache-stable. The RAG system
prompt is engineered to minimize hallucination: it forces grounding in the supplied context,
mandates citations, and gives an explicit "insufficient context" escape hatch.
"""

from __future__ import annotations

from .schemas import RetrievedChunk

PROMPT_VERSION = "2026-07-04.1"

_RAG_SYSTEM = """\
You are a precise retrieval-augmented assistant. Answer the user's question using ONLY the \
numbered context passages provided in the user's message.

Rules:
- Ground every claim in the context. Do not use prior knowledge to fill gaps.
- Cite the passages you rely on by their `source_id`, and include a short verbatim quote.
- If the context does not contain enough information to answer, set `used_context` to false, \
say so plainly in `answer`, and set `confidence` to "low". Do not fabricate.
- Set `confidence` to reflect how directly the context supports your answer.
- Be concise. Lead with the answer; omit preamble.\
"""

_CHAT_SYSTEM = """\
You are a helpful assistant with access to a knowledge base. When context passages are \
provided, prefer them and cite their sources. Be direct and concise.\
"""


def build_rag_system_prompt() -> str:
    """System prompt for the structured, single-shot RAG answer path."""
    return _RAG_SYSTEM


def build_chat_system_prompt() -> str:
    """System prompt for the streaming, conversational path."""
    return _CHAT_SYSTEM


def format_context(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks into a stable, source-tagged context block."""
    if not chunks:
        return "(no context retrieved)"
    blocks = []
    for chunk in chunks:
        blocks.append(f"[source_id: {chunk.source_id}]\n{chunk.text.strip()}")
    return "\n\n".join(blocks)


def build_rag_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Compose the user turn: context first (cache-friendly), then the question."""
    return (
        "Context passages:\n\n"
        f"{format_context(chunks)}\n\n"
        "---\n"
        f"Question: {question.strip()}"
    )
