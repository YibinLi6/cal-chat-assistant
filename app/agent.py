"""The conversational engine, now provider-agnostic.

`Assistant` is app-wide: it owns the cal.com client, the selected LLM provider, and
the (single-user) account context. `Conversation` is per chat session and owns the
message history. If the active provider becomes unavailable mid-session (e.g. an
expired key), the conversation transparently falls back to the `none` provider
instead of crashing.
"""
from __future__ import annotations

from typing import Any, AsyncIterator

from .calcom import CalComClient
from .config import settings
from .providers import LLMProvider, NoneProvider, ProviderUnavailable, build_provider
from .tools import SessionContext


class Assistant:
    """Shared, app-wide. Owns the cal.com client, the LLM provider, and account context."""

    def __init__(self) -> None:
        if settings.use_mock_calcom():
            from .mockcal import MockCalClient

            self.cal: Any = MockCalClient()
            self.calendar = "mock"
        else:
            self.cal = CalComClient(settings.calcom_api_key, settings.calcom_base_url)
            self.calendar = "live"
        self.provider: LLMProvider = build_provider(settings)
        self.ctx: SessionContext | None = None

    async def ensure_loaded(self) -> SessionContext:
        if self.ctx is None:
            me = await self.cal.get_me()
            event_types = await self.cal.list_event_types()
            self.ctx = SessionContext(
                time_zone=me.get("timeZone") or "UTC",
                user_name=me.get("name") or "",
                user_email=me.get("email") or "",
                event_types=event_types,
            )
        return self.ctx

    async def aclose(self) -> None:
        await self.cal.aclose()

    def new_conversation(self) -> "Conversation":
        return Conversation(self)


class Conversation:
    def __init__(self, assistant: Assistant) -> None:
        self._assistant = assistant
        self.provider: LLMProvider = assistant.provider
        self.history: list[Any] = self.provider.new_session()

    async def send(self, user_text: str) -> AsyncIterator[dict[str, Any]]:
        """Run one user turn, yielding provider-neutral events (see providers/base.py)."""
        ctx = await self._assistant.ensure_loaded()
        try:
            async for event in self.provider.run_turn(self.history, user_text, ctx=ctx, cal=self._assistant.cal):
                yield event
        except ProviderUnavailable as exc:
            # Requirement: on provider failure, fall back to `none` instead of crashing.
            self.provider = NoneProvider(str(exc))
            self.history = self.provider.new_session()
            async for event in self.provider.run_turn(self.history, user_text, ctx=ctx, cal=self._assistant.cal):
                yield event
        except Exception as exc:  # any other error → surface, don't crash
            yield {"type": "error", "text": f"{type(exc).__name__}: {exc}"}

    def reset(self) -> None:
        # Restore the configured provider so a transient fallback can recover.
        self.provider = self._assistant.provider
        self.history = self.provider.new_session()
