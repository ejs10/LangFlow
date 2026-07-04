"""A small, dependency-light vector store with JSON persistence.

Embeddings are held in a single contiguous matrix so similarity search is one vectorized
dot product (cosine, since all vectors are L2-normalized). This is intentionally simple and
swappable: the pipeline only depends on ``add`` / ``search`` / ``save`` / ``load``, so a
production deployment can drop in FAISS, pgvector, Pinecone, etc. behind the same surface.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import numpy as np

from .schemas import RetrievedChunk


class VectorStore:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self._ids: list[str] = []
        self._texts: list[str] = []
        self._metadata: list[dict[str, str]] = []
        self._matrix = np.zeros((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def sources(self) -> set[str]:
        return {m.get("source", "unknown") for m in self._metadata}

    def add(
        self,
        texts: list[str],
        embeddings: np.ndarray,
        metadata: list[dict[str, str]],
    ) -> list[str]:
        """Add records. Returns the generated ids."""
        if not (len(texts) == embeddings.shape[0] == len(metadata)):
            raise ValueError("texts, embeddings, and metadata must be the same length")
        if embeddings.ndim != 2 or embeddings.shape[1] != self.dim:
            raise ValueError(f"embeddings must have shape (n, {self.dim})")

        ids = [uuid.uuid4().hex for _ in texts]
        self._ids.extend(ids)
        self._texts.extend(texts)
        self._metadata.extend(metadata)
        self._matrix = (
            embeddings.astype(np.float32)
            if self._matrix.shape[0] == 0
            else np.vstack([self._matrix, embeddings.astype(np.float32)])
        )
        return ids

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        *,
        source: str | None = None,
    ) -> list[RetrievedChunk]:
        """Return the ``top_k`` most similar chunks, optionally filtered to one source."""
        if len(self) == 0:
            return []

        query = query_embedding.reshape(-1).astype(np.float32)
        scores = self._matrix @ query  # cosine similarity (all vectors normalized)

        candidate_idx = np.arange(len(self))
        if source is not None:
            mask = np.array([m.get("source") == source for m in self._metadata])
            candidate_idx = candidate_idx[mask]
            if candidate_idx.size == 0:
                return []
            scores = scores[candidate_idx]

        k = min(top_k, candidate_idx.size)
        top = np.argsort(scores)[::-1][:k]
        return [
            RetrievedChunk(
                id=self._ids[candidate_idx[i]],
                text=self._texts[candidate_idx[i]],
                score=float(scores[i]),
                metadata=self._metadata[candidate_idx[i]],
            )
            for i in top
        ]

    # --- Persistence -------------------------------------------------------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dim": self.dim,
            "ids": self._ids,
            "texts": self._texts,
            "metadata": self._metadata,
            "embeddings": self._matrix.tolist(),
        }
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(path)  # atomic swap — never leaves a half-written store

    @classmethod
    def load(cls, path: Path) -> "VectorStore":
        data = json.loads(path.read_text(encoding="utf-8"))
        store = cls(dim=data["dim"])
        store._ids = data["ids"]
        store._texts = data["texts"]
        store._metadata = data["metadata"]
        store._matrix = np.asarray(data["embeddings"], dtype=np.float32).reshape(-1, data["dim"])
        return store

    @classmethod
    def load_or_create(cls, path: Path, dim: int) -> "VectorStore":
        if path.exists():
            store = cls.load(path)
            if store.dim != dim:
                raise ValueError(
                    f"Store at {path} has dim {store.dim}, but the current embedder produces "
                    f"dim {dim}. Delete the store or switch embedding settings back."
                )
            return store
        return cls(dim=dim)
