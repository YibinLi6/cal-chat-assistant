"""The no-LLM provider — a first-class *review mode*.

Used when LLM_PROVIDER=none (the easiest way to run the project with no paid LLM
credentials), or as the graceful fallback when the configured provider has no/invalid
credentials. Instead of an LLM it runs a small rule-based interpreter (app.review)
that drives the same cal.com tools, so the four required workflows — list / book /
cancel / reschedule — all work end-to-end against the (mock or real) calendar.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, AsyncIterator, Callable

from .. import review
from ..calcom import CalComClient
from ..tools import ConfirmationStore, SessionContext
from .base import LLMProvider


def _default_clock() -> datetime:
    return datetime.now(timezone.utc)


class NoneProvider(LLMProvider):
    name = "none"

    def __init__(self, reason: str | None = None, clock: Callable[[], datetime] | None = None) -> None:
        self.reason = reason
        self._clock = clock or _default_clock
        self._noted = False

    async def run_turn(
        self, history: list[Any], user_text: str, *, ctx: SessionContext, cal: CalComClient,
        confirmations: ConfirmationStore | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        # Review mode is deterministic and runs only against the mock calendar, so it
        # doesn't use the confirmation handshake (accepted for signature parity).
        from zoneinfo import ZoneInfo

        if self.reason and not self._noted:
            self._noted = True
            yield {"type": "text", "text": f"(Heads up: the configured LLM is unavailable — {self.reason}. Running in rule-based review mode.)\n\n"}

        now = self._clock().astimezone(ZoneInfo(ctx.time_zone))
        async for event in review.handle(user_text, ctx=ctx, cal=cal, now=now):
            yield event
        yield {"type": "done"}
