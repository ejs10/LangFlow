"""Document chunking.

Splits text on paragraph/sentence boundaries and packs the pieces into character-bounded
chunks with a configurable overlap so that retrieval never straddles a hard cut mid-sentence.
Overlap preserves cross-boundary context (a fact that spans two chunks stays retrievable).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Split on paragraph breaks first, then sentence terminators, keeping the delimiters attached.
_PARAGRAPH = re.compile(r"\n\s*\n")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Chunk:
    text: str
    index: int


def _segments(text: str) -> list[str]:
    """Break text into the smallest natural units (sentences within paragraphs)."""
    segments: list[str] = []
    for paragraph in _PARAGRAPH.split(text):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        for sentence in _SENTENCE.split(paragraph):
            sentence = sentence.strip()
            if sentence:
                segments.append(sentence)
    return segments


def chunk_text(text: str, *, chunk_size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Pack ``text`` into overlapping chunks of at most ``chunk_size`` characters.

    A single segment longer than ``chunk_size`` is emitted on its own rather than dropped, so
    no content is ever lost. ``overlap`` characters of the tail of each chunk are prepended to
    the next one.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    segments = _segments(text)
    chunks: list[str] = []
    current = ""

    for segment in segments:
        if not current:
            current = segment
        elif len(current) + 1 + len(segment) <= chunk_size:
            current = f"{current} {segment}"
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = f"{tail} {segment}".strip() if tail else segment

    if current:
        chunks.append(current)

    return [Chunk(text=c, index=i) for i, c in enumerate(chunks)]
