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
from .tools import ConfirmationStore, SessionContext


class Assistant:
    """Shared, app-wide. Owns the cal.com client, the LLM provider, and account context."""

    def __init__(self) -> None:
        self.provider: LLMProvider = build_provider(settings)
        # Review mode must never touch a live calendar — whether it was chosen
        # (LLM_PROVIDER=none) or fallen back to at startup (e.g. a missing key
        # downgrades the configured provider to NoneProvider). Either way, use the mock.
        review_mode = isinstance(self.provider, NoneProvider)
        if settings.use_mock_calcom() or review_mode:
            from .mockcal import MockCalClient

            self.cal: Any = MockCalClient()
            self.calendar = "mock"
        else:
            self.cal = CalComClient(settings.calcom_api_key, settings.calcom_base_url)
            self.calendar = "live"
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
        self.confirmations = ConfirmationStore()
        self._fell_back = False
        self._fallback_cal: Any = None
        self._fallback_ctx: SessionContext | None = None

    async def send(self, user_text: str) -> AsyncIterator[dict[str, Any]]:
        """Run one user turn, yielding provider-neutral events (see providers/base.py)."""
        self.confirmations.begin_turn()
        ctx = await self._assistant.ensure_loaded()
        cal: Any = self._assistant.cal
        if self._fell_back:
            cal, ctx = await self._review_cal_ctx()
        try:
            async for event in self.provider.run_turn(
                self.history, user_text, ctx=ctx, cal=cal, confirmations=self.confirmations
            ):
                yield event
        except ProviderUnavailable as exc:
            # On provider failure, fall back to review mode — and crucially do NOT keep
            # writing to the live calendar: switch to a mock so the rule-based interpreter
            # can't mutate the user's real bookings.
            self._fell_back = True
            self.provider = NoneProvider(str(exc))
            self.history = self.provider.new_session()
            cal, ctx = await self._review_cal_ctx()
            async for event in self.provider.run_turn(
                self.history, user_text, ctx=ctx, cal=cal, confirmations=self.confirmations
            ):
                yield event
        except Exception as exc:  # any other error → surface, don't crash
            yield {"type": "error", "text": f"{type(exc).__name__}: {exc}"}

    async def _review_cal_ctx(self) -> tuple[Any, SessionContext]:
        """Calendar + context for the no-LLM review fallback — always a mock, never live."""
        if not isinstance(self._assistant.cal, CalComClient):
            # already a mock calendar; reuse it and its loaded context
            return self._assistant.cal, await self._assistant.ensure_loaded()
        if self._fallback_cal is None:
            from .mockcal import MockCalClient

            self._fallback_cal = MockCalClient()
            me = await self._fallback_cal.get_me()
            ets = await self._fallback_cal.list_event_types()
            self._fallback_ctx = SessionContext(
                time_zone=me.get("timeZone") or "UTC",
                user_name=me.get("name") or "",
                user_email=me.get("email") or "",
                event_types=ets,
            )
        return self._fallback_cal, self._fallback_ctx

    def reset(self) -> None:
        # Restore the configured provider so a transient fallback can recover.
        self.provider = self._assistant.provider
        self.history = self.provider.new_session()
        self.confirmations = ConfirmationStore()
        self._fell_back = False
        # Drop any fallback mock state so a fresh session doesn't inherit a mutated
        # mock calendar from a previous fallback.
        self._fallback_cal = None
        self._fallback_ctx = None
