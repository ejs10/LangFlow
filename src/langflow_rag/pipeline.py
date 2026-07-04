"""The RAG pipeline — orchestrates ingest and query end to end.

    ingest:  text -> chunk -> embed -> vector store (persisted)
    query:   question -> embed -> dense retrieve (over-fetch) -> BM25 rerank ->
             prompt assembly -> Claude (structured) -> validated RAGAnswer + sources

Retrieval works fully offline; only the final generation step needs an API key. When no key
is configured, ``query(generate=False)`` returns the retrieved context so the pipeline stays
useful and testable without credentials.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_text
from .config import Settings
from .embeddings import Embedder, build_embedder
from .llm import ClaudeClient
from .memory import ConversationMemory
from .prompts import (
    build_chat_system_prompt,
    build_rag_system_prompt,
    build_rag_user_prompt,
    format_context,
)
from .rerank import rerank
from .schemas import RAGAnswer, RetrievedChunk
from .vectorstore import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class QueryResult:
    """The outcome of a query: retrieved evidence plus an optional generated answer."""

    question: str
    chunks: list[RetrievedChunk]
    answer: RAGAnswer | None  # None when generation is disabled/skipped


class RAGPipeline:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        embedder: Embedder | None = None,
        store: VectorStore | None = None,
        client: ClaudeClient | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self.embedder = embedder or build_embedder(self.settings)
        self.store = store or VectorStore.load_or_create(
            self.settings.store_path, self.embedder.dim
        )
        self.client = client or ClaudeClient(self.settings)

    # --- Ingestion ---------------------------------------------------------
    def ingest_text(self, text: str, *, source: str) -> int:
        """Chunk, embed, and store ``text``. Returns the number of chunks added."""
        chunks = chunk_text(
            text,
            chunk_size=self.settings.chunk_size,
            overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            return 0
        embeddings = self.embedder.embed([c.text for c in chunks])
        metadata = [
            {"source": source, "chunk_index": str(c.index)} for c in chunks
        ]
        self.store.add([c.text for c in chunks], embeddings, metadata)
        logger.info("Ingested %d chunks from %s", len(chunks), source)
        return len(chunks)

    def ingest_path(self, path: Path) -> int:
        """Ingest a single UTF-8 text file, tagging chunks with its name."""
        text = path.read_text(encoding="utf-8")
        return self.ingest_text(text, source=path.name)

    def ingest_directory(self, directory: Path, *, pattern: str = "*.txt") -> int:
        total = 0
        for path in sorted(directory.rglob(pattern)):
            total += self.ingest_path(path)
        return total

    def persist(self) -> None:
        self.store.save(self.settings.store_path)

    # --- Retrieval ---------------------------------------------------------
    def retrieve(self, question: str, *, source: str | None = None) -> list[RetrievedChunk]:
        """Dense retrieval with over-fetch, then optional BM25 reranking to ``top_k``."""
        if len(self.store) == 0:
            return []
        query_vec = self.embedder.embed([question])[0]
        fetch_k = (
            self.settings.top_k * self.settings.retrieval_multiplier
            if self.settings.rerank
            else self.settings.top_k
        )
        candidates = self.store.search(query_vec, top_k=fetch_k, source=source)
        if self.settings.rerank:
            return rerank(question, candidates, self.settings.top_k)
        return candidates[: self.settings.top_k]

    # --- Query (retrieve + generate) --------------------------------------
    def query(
        self,
        question: str,
        *,
        source: str | None = None,
        generate: bool = True,
    ) -> QueryResult:
        """Full RAG: retrieve context and, if enabled, generate a validated answer."""
        chunks = self.retrieve(question, source=source)
        answer: RAGAnswer | None = None
        if generate and self.client.available:
            system = build_rag_system_prompt()
            user = build_rag_user_prompt(question, chunks)
            answer = self.client.answer(system, user)
        elif generate and not self.client.available:
            logger.warning("Generation requested but no API key — returning retrieval only.")
        return QueryResult(question=question, chunks=chunks, answer=answer)

    # --- Conversational chat ----------------------------------------------
    def stream_chat(self, question: str, memory: ConversationMemory):
        """Retrieve context, then stream a grounded conversational reply.

        Yields text deltas. Retrieved context is prepended to the user's turn so the model
        answers from the knowledge base while keeping full conversation history.
        """
        chunks = self.retrieve(question)
        context = format_context(chunks)
        augmented = f"Context passages:\n\n{context}\n\n---\nUser: {question.strip()}"
        memory.add_user(augmented)

        pieces: list[str] = []
        for delta in self.client.stream_chat(build_chat_system_prompt(), memory.to_api()):
            pieces.append(delta)
            yield delta
        memory.add_assistant("".join(pieces))
