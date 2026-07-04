"""Pydantic models — the typed contract for structured LLM output and internal data.

``RAGAnswer`` doubles as the JSON-schema handed to Claude's structured-output feature, so
it deliberately avoids unsupported constraints (min/max length, patterns). The prompt does
the qualitative steering; the schema guarantees the shape.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """A single grounding reference tying a claim back to a retrieved chunk."""

    source_id: str = Field(description="The `source_id` of the context chunk this claim relies on.")
    quote: str = Field(description="A short verbatim quote from that chunk supporting the claim.")


class RAGAnswer(BaseModel):
    """The structured answer Claude must return. Validated on every generation."""

    answer: str = Field(description="The answer to the user's question, grounded in the context.")
    citations: list[Citation] = Field(
        default_factory=list,
        description="Sources supporting the answer. Empty only when the answer used no context.",
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="How well the retrieved context supports the answer."
    )
    used_context: bool = Field(
        description="True if the answer draws on the provided context; false if it could not be answered from it."
    )


class RetrievedChunk(BaseModel):
    """A chunk returned from the vector store, with its relevance score."""

    id: str
    text: str
    score: float
    metadata: dict[str, str] = Field(default_factory=dict)

    @property
    def source_id(self) -> str:
        """Stable, human-meaningful identifier used in prompts and citations."""
        source = self.metadata.get("source", "unknown")
        chunk = self.metadata.get("chunk_index", "0")
        return f"{source}#{chunk}"
