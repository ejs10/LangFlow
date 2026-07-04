"""Conversation memory with a token budget.

The Messages API is stateless, so multi-turn context is our responsibility. This keeps the
running transcript and trims the oldest turns once an estimated token budget is exceeded,
always preserving turn-pair alignment (the API requires the first message to be ``user``).
Token counting uses a fast ~4-chars/token heuristic so memory management stays offline and
free; swap in ``client.messages.count_tokens`` if exactness matters.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Message:
    role: str  # "user" | "assistant"
    content: str


@dataclass
class ConversationMemory:
    max_tokens: int = 4000
    messages: list[Message] = field(default_factory=list)

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        return max(1, len(text) // 4)

    def add_user(self, content: str) -> None:
        self.messages.append(Message("user", content))
        self._trim()

    def add_assistant(self, content: str) -> None:
        self.messages.append(Message("assistant", content))
        self._trim()

    def to_api(self) -> list[dict[str, str]]:
        """Render as the ``messages`` payload for the Messages API."""
        return [{"role": m.role, "content": m.content} for m in self.messages]

    def _trim(self) -> None:
        """Drop oldest messages until under budget, keeping a valid user-first transcript."""
        total = sum(self._estimate_tokens(m.content) for m in self.messages)
        while total > self.max_tokens and len(self.messages) > 1:
            removed = self.messages.pop(0)
            total -= self._estimate_tokens(removed.content)
        # The API requires the conversation to start with a user turn.
        while self.messages and self.messages[0].role != "user":
            self.messages.pop(0)
