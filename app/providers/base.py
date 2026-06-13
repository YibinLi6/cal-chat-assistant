"""Provider abstraction shared by the Anthropic, OpenAI-compatible, and none providers.

A provider owns one thing: how to run a single user turn against its LLM, including
the tool-calling loop. It mutates a provider-native ``history`` list and yields a
common stream of events so the rest of the app (web + CLI) is provider-agnostic:

    {"type": "text", "text": str}              assistant prose (streamed)
    {"type": "status", "text": str}            transient status (e.g. "thinking")
    {"type": "tool_call", "name", "input"}     a tool is being invoked
    {"type": "tool_result", "name", "result"}  its result
    {"type": "done"}                           turn finished
    {"type": "error", "text": str}             non-fatal error, surfaced to the user
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, AsyncIterator

from ..calcom import CalComClient
from ..tools import ConfirmationStore, SessionContext

MAX_TOOL_ITERATIONS = 8


class ProviderUnavailable(Exception):
    """Raised when a provider cannot serve (bad/expired key, unreachable endpoint).

    The conversation catches this and falls back to the `none` provider instead of
    crashing.
    """


class LLMProvider(ABC):
    name: str = "base"

    def new_session(self) -> list[Any]:
        """Return a fresh, provider-native message history container."""
        return []

    @abstractmethod
    async def run_turn(
        self,
        history: list[Any],
        user_text: str,
        *,
        ctx: SessionContext,
        cal: CalComClient,
        confirmations: ConfirmationStore | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Run one user turn, appending to ``history`` and yielding events.

        ``confirmations`` (when provided) gates calendar mutations behind a two-step
        server-side token handshake; it is forwarded to ``dispatch``.
        """
        raise NotImplementedError
        yield  # pragma: no cover  (makes this an async generator for type-checkers)
