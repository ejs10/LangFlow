"""Pluggable embedding providers.

Two implementations ship out of the box:

* ``HashingEmbedder`` — a deterministic, dependency-free, offline embedder (hashed bag of
  words with signed buckets). It needs no API key, so ingest/retrieve and the whole test
  suite run anywhere. It captures lexical similarity, which is enough for a working demo.
* ``VoyageEmbedder`` — production-grade dense embeddings via Voyage AI (Anthropic's
  recommended embedding provider). Requires ``pip install 'langflow-rag[voyage]'`` and a key.

Both conform to the ``Embedder`` protocol, so the pipeline is agnostic to which is active.
"""

from __future__ import annotations

import hashlib
import re
from typing import Protocol, runtime_checkable

import numpy as np

from .config import Settings

_TOKEN = re.compile(r"[a-z0-9]+")


@runtime_checkable
class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return an ``(len(texts), dim)`` float32 array of L2-normalized embeddings."""
        ...


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashingEmbedder:
    """Offline hashed bag-of-words embedder. Deterministic and API-key-free."""

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim

    def _hash(self, token: str) -> tuple[int, float]:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "big")
        bucket = value % self.dim
        sign = 1.0 if (value >> 63) & 1 else -1.0  # sign from a separate bit avoids bias
        return bucket, sign

    def embed(self, texts: list[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in _TOKEN.findall(text.lower()):
                bucket, sign = self._hash(token)
                vectors[row, bucket] += sign
        return _l2_normalize(vectors)


class VoyageEmbedder:
    """Dense embeddings via Voyage AI. Lazily imports the optional SDK."""

    # Native output dimensions for common Voyage models.
    _DIMS = {"voyage-3": 1024, "voyage-3-lite": 512, "voyage-3-large": 1024}

    def __init__(self, api_key: str, model: str = "voyage-3") -> None:
        try:
            import voyageai  # noqa: PLC0415 — optional dependency, imported on demand
        except ImportError as exc:  # pragma: no cover - exercised only without the extra
            raise ImportError(
                "The 'voyage' embedding provider requires the voyageai package. "
                "Install it with: pip install 'langflow-rag[voyage]'"
            ) from exc
        self._client = voyageai.Client(api_key=api_key)
        self.model = model
        self.dim = self._DIMS.get(model, 1024)

    def embed(self, texts: list[str]) -> np.ndarray:
        result = self._client.embed(texts, model=self.model, input_type="document")
        return _l2_normalize(np.asarray(result.embeddings, dtype=np.float32))


def build_embedder(settings: Settings) -> Embedder:
    """Instantiate the embedder selected in ``settings``."""
    if settings.embedding_provider == "voyage":
        if not settings.voyage_api_key:
            raise ValueError(
                "embedding_provider='voyage' requires VOYAGE_API_KEY to be set."
            )
        return VoyageEmbedder(settings.voyage_api_key, settings.voyage_model)
    return HashingEmbedder(settings.embedding_dim)
