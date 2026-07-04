"""Claude client wrapper.

Encapsulates every generation concern the rest of the app shouldn't care about:

* **Secure credentials** — the key is read from the environment, never hardcoded, and the
  client degrades gracefully (``available == False``) when it's absent so ingest/retrieve
  still work offline.
* **Structured output** — ``answer`` returns a validated ``RAGAnswer`` via the SDK's
  ``messages.parse`` (JSON-schema constrained), eliminating brittle string parsing.
* **Adaptive thinking + effort** — enabled per the current Opus 4.8 request surface.
* **Model fallback** — on overload/5xx the request is retried on the next model in the list.
* **Retries** — the SDK's built-in exponential backoff handles 429/5xx; we set a sane bound.
* **Streaming** — ``stream_chat`` yields text deltas for responsive conversational UX.

The model IDs and request shape follow the current Claude API (adaptive thinking only;
``budget_tokens`` and sampling params are intentionally absent — they 400 on Opus 4.8).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator

from .config import Settings
from .schemas import RAGAnswer

logger = logging.getLogger(__name__)

# Errors that make sense to retry on a *different* model rather than the same one.
_FALLBACK_STATUS = {429, 500, 502, 503, 529}


class ClaudeClient:
    """Thin, opinionated wrapper over the Anthropic SDK for this pipeline's needs."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._models = [settings.model, *settings.fallback_models]
        self._client = None

        api_key = settings.anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            logger.warning(
                "ANTHROPIC_API_KEY is not set — answer generation is disabled. "
                "Ingest and retrieval still work."
            )
            return
        try:
            import anthropic  # noqa: PLC0415 — imported lazily so offline use needs no SDK
        except ImportError:  # pragma: no cover
            logger.warning("anthropic package not installed — answer generation is disabled.")
            return
        # max_retries drives the SDK's built-in exponential backoff for 408/409/429/5xx.
        self._client = anthropic.Anthropic(api_key=api_key, max_retries=4)

    @property
    def available(self) -> bool:
        """True when a real API client is configured."""
        return self._client is not None

    def _ensure(self):
        if self._client is None:
            raise RuntimeError(
                "No Anthropic client available. Set ANTHROPIC_API_KEY to enable generation."
            )
        return self._client

    def answer(self, system: str, user: str) -> RAGAnswer:
        """Generate a schema-validated ``RAGAnswer``, falling back across models on overload."""
        client = self._ensure()
        last_error: Exception | None = None

        for model in self._models:
            try:
                response = client.messages.parse(
                    model=model,
                    max_tokens=self._settings.max_tokens,
                    thinking={"type": "adaptive"},
                    system=system,
                    messages=[{"role": "user", "content": user}],
                    output_format=RAGAnswer,
                )
                parsed = response.parsed_output
                if parsed is None:  # refusal or non-conforming output
                    raise RuntimeError(f"Model {model} returned no parseable answer.")
                return parsed
            except Exception as exc:  # noqa: BLE001 — decide retry-on-fallback by status
                last_error = exc
                if self._should_fallback(exc) and model != self._models[-1]:
                    logger.warning("Model %s failed (%s); falling back.", model, exc)
                    continue
                raise
        assert last_error is not None
        raise last_error

    def stream_chat(self, system: str, messages: list[dict[str, str]]) -> Iterator[str]:
        """Stream a conversational reply as text deltas (uses the primary model)."""
        client = self._ensure()
        with client.messages.stream(
            model=self._settings.model,
            max_tokens=self._settings.max_tokens,
            thinking={"type": "adaptive"},
            output_config={"effort": self._settings.effort},
            system=system,
            messages=messages,
        ) as stream:
            yield from stream.text_stream

    @staticmethod
    def _should_fallback(exc: Exception) -> bool:
        status = getattr(exc, "status_code", None)
        return isinstance(status, int) and status in _FALLBACK_STATUS
