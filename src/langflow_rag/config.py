"""Central configuration, sourced from environment variables and an optional ``.env`` file.

All settings carry the ``LANGFLOW_`` prefix except the provider API keys, which use the
conventional unprefixed names so the underlying SDKs pick them up too. Secrets are never
written to logs — only their presence is reported.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the RAG pipeline."""

    model_config = SettingsConfigDict(
        env_prefix="LANGFLOW_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Credentials (unprefixed; also consumed by the provider SDKs) ---
    anthropic_api_key: str | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    voyage_api_key: str | None = Field(default=None, validation_alias="VOYAGE_API_KEY")

    # --- Generation ---
    model: str = "claude-opus-4-8"
    fallback_models: list[str] = Field(default_factory=lambda: ["claude-sonnet-5"])
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "high"
    max_tokens: int = 4096

    # --- Embeddings ---
    embedding_provider: Literal["hash", "voyage"] = "hash"
    embedding_dim: int = 512  # only used by the offline hash provider
    voyage_model: str = "voyage-3"

    # --- Chunking ---
    chunk_size: int = 800  # characters per chunk (before overlap)
    chunk_overlap: int = 120

    # --- Retrieval ---
    top_k: int = 5
    rerank: bool = True
    retrieval_multiplier: int = 4  # over-fetch before reranking

    # --- Persistence ---
    store_path: Path = Path(".langflow/store.json")

    # --- Conversation memory ---
    max_history_tokens: int = 4000

    def redacted(self) -> dict[str, object]:
        """A log-safe view of the config with secrets reduced to a boolean presence flag."""
        data = self.model_dump()
        data["anthropic_api_key"] = bool(self.anthropic_api_key)
        data["voyage_api_key"] = bool(self.voyage_api_key)
        data["store_path"] = str(self.store_path)
        return data
