"""Tests for provider selection, no-key fallback, the OpenAI loop, and runtime fallback."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from app.config import Settings
from app.providers import (
    AnthropicProvider,
    NoneProvider,
    OpenAICompatibleProvider,
    ProviderUnavailable,
    build_provider,
)
from app.providers.base import LLMProvider
from app.agent import Conversation
from app.tools import SessionContext, openai_tools


def _run(coro):
    return asyncio.run(coro)


async def _drain(agen):
    return [ev async for ev in agen]


def _settings(**over):
    # _env_file=None keeps tests independent of any local .env
    base = {"calcom_api_key": "cal_test", "_env_file": None}
    base.update(over)
    return Settings(**base)


def _ctx():
    return SessionContext(time_zone="America/New_York", user_name="DereK", user_email="d@e.com", event_types=[])


# ── provider selection ──────────────────────────────────────────────────────
def test_select_anthropic_with_key():
    p = build_provider(_settings(llm_provider="anthropic", anthropic_api_key="sk-ant-x"))
    assert isinstance(p, AnthropicProvider)
    assert p.name == "anthropic"


def test_select_openai_compatible_with_full_config():
    p = build_provider(_settings(
        llm_provider="openai_compatible",
        openai_compatible_api_key="sk-x",
        openai_compatible_base_url="https://api.example.com/v1",
        openai_compatible_model="some-model",
    ))
    assert isinstance(p, OpenAICompatibleProvider)
    assert p.name == "openai_compatible"


def test_select_none():
    p = build_provider(_settings(llm_provider="none"))
    assert isinstance(p, NoneProvider)


def test_unknown_provider_falls_back_to_none():
    p = build_provider(_settings(llm_provider="banana"))
    assert isinstance(p, NoneProvider)
    assert "Unknown" in (p.reason or "")


# ── no-key / missing-config fallback ─────────────────────────────────────────
def test_anthropic_without_key_falls_back_to_none():
    p = build_provider(_settings(llm_provider="anthropic", anthropic_api_key=""))
    assert isinstance(p, NoneProvider)
    assert "ANTHROPIC_API_KEY" in (p.reason or "")


def test_openai_compatible_missing_fields_falls_back_to_none():
    p = build_provider(_settings(llm_provider="openai_compatible", openai_compatible_api_key="sk-x"))
    assert isinstance(p, NoneProvider)
    # base_url + model are missing and should be reported
    assert "OPENAI_COMPATIBLE_BASE_URL" in (p.reason or "")
    assert "OPENAI_COMPATIBLE_MODEL" in (p.reason or "")


def test_none_provider_responds_without_crashing():
    # An unrecognised message yields review-mode help, never a crash.
    p = NoneProvider()
    events = _run(_drain(p.run_turn([], "hello there", ctx=_ctx(), cal=None)))
    assert events[-1]["type"] == "done"
    text = "".join(e["text"] for e in events if e["type"] == "text")
    assert "review mode" in text.lower()


# ── tool schema conversion ───────────────────────────────────────────────────
def test_openai_tools_schema_shape():
    tools = openai_tools()
    names = {t["function"]["name"] for t in tools}
    assert {"find_available_slots", "list_bookings", "create_booking", "cancel_booking", "reschedule_booking"} <= names
    one = tools[0]
    assert one["type"] == "function"
    assert "parameters" in one["function"] and one["function"]["parameters"]["type"] == "object"


# ── OpenAI provider loop, driven by a fake client ────────────────────────────
def _chunk(content=None, tool_calls=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(delta=delta, finish_reason=None)])


def _tc(index, cid, name, arguments):
    return SimpleNamespace(index=index, id=cid, function=SimpleNamespace(name=name, arguments=arguments))


class FakeStream:
    def __init__(self, chunks):
        self._chunks = chunks

    def __aiter__(self):
        async def gen():
            for c in self._chunks:
                yield c
        return gen()


class FakeOpenAIClient:
    """Returns queued chunk-lists on successive create() calls."""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        return FakeStream(self._responses.pop(0))


class FakeCal:
    async def list_bookings(self, status=None, take=50, sort_start="asc"):
        return []


def test_openai_loop_handles_tool_call_then_answer():
    # Turn 1: model asks for list_bookings.  Turn 2: model gives a final answer.
    fake = FakeOpenAIClient([
        [_chunk(tool_calls=[_tc(0, "call_1", "list_bookings", '{"filter": "upcoming"}')])],
        [_chunk(content="You have nothing upcoming.")],
    ])
    provider = OpenAICompatibleProvider(api_key="k", base_url="http://x", model="m", client=fake)
    history: list = []
    events = _run(_drain(provider.run_turn(history, "what's on my calendar?", ctx=_ctx(), cal=FakeCal())))

    kinds = [e["type"] for e in events]
    assert "tool_call" in kinds and "tool_result" in kinds and "done" in kinds
    tool_call = next(e for e in events if e["type"] == "tool_call")
    assert tool_call["name"] == "list_bookings"
    assert tool_call["input"] == {"filter": "upcoming"}
    text = "".join(e["text"] for e in events if e["type"] == "text")
    assert "nothing upcoming" in text
    # history: user, assistant(tool_calls), tool result, assistant(final)
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant" and history[1]["tool_calls"][0]["function"]["name"] == "list_bookings"
    assert history[2]["role"] == "tool" and history[2]["tool_call_id"] == "call_1"
    assert history[3]["role"] == "assistant"
    assert len(fake.calls) == 2  # one call per loop iteration


# ── runtime fallback to none when a provider becomes unavailable ─────────────
class RaisingProvider(LLMProvider):
    name = "raiser"

    async def run_turn(self, history, user_text, *, ctx, cal):
        raise ProviderUnavailable("token expired")
        yield  # pragma: no cover


class FakeAssistant:
    def __init__(self, provider):
        self.provider = provider
        self.cal = FakeCal()

    async def ensure_loaded(self):
        return SessionContext(time_zone="America/New_York", user_name="D", user_email="d@e.com", event_types=[])


def test_conversation_falls_back_to_none_on_provider_failure():
    convo = Conversation(FakeAssistant(RaisingProvider()))
    events = _run(_drain(convo.send("hi")))
    assert isinstance(convo.provider, NoneProvider)
    text = "".join(e["text"] for e in events if e["type"] == "text")
    assert "token expired" in text  # the reason is surfaced, not the key
    assert events[-1]["type"] == "done"
