"""End-to-end tests for the no-LLM review mode: the four required workflows
(list / book / cancel / reschedule) running against the in-memory mock calendar."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import httpx

from app.calcom import CalComClient
from app.mockcal import MockCalClient
from app.providers.none_provider import NoneProvider
from app.tools import SessionContext
from app.calcom import EventType

# Fixed clock so "today"/"tomorrow"/"3pm" resolve deterministically:
# Monday 2026-06-15, 09:00 America/New_York (3pm is still in the future).
FIXED = datetime(2026, 6, 15, 13, 0, tzinfo=timezone.utc)


def _clock():
    return FIXED


def _run(coro):
    return asyncio.run(coro)


async def _setup():
    cal = MockCalClient(clock=_clock)
    me = await cal.get_me()
    ets = await cal.list_event_types()
    ctx = SessionContext(time_zone=me["timeZone"], user_name=me["name"], user_email=me["email"], event_types=ets)
    return cal, ctx, NoneProvider(clock=_clock)


async def _turn(prov, cal, ctx, text):
    return [ev async for ev in prov.run_turn([], text, ctx=ctx, cal=cal)]


def _accepted_local(cal, tz="America/New_York"):
    z = ZoneInfo(tz)
    out = []
    for b in cal._bookings:
        if b["status"] == "accepted":
            dt = datetime.fromisoformat(b["start"].replace("Z", "+00:00")).astimezone(z)
            out.append((dt.hour, dt.minute, b["attendees"][0]["name"]))
    return out


def _tool_names(events):
    return [e["name"] for e in events if e["type"] == "tool_call"]


# ── 1. list ──────────────────────────────────────────────────────────────────
def test_review_list_bookings():
    async def go():
        cal, ctx, prov = await _setup()
        return await _turn(prov, cal, ctx, "what's on my calendar tomorrow")

    events = _run(go())
    assert "list_bookings" in _tool_names(events)
    text = "".join(e["text"] for e in events if e["type"] == "text")
    assert "Priya Shah" in text  # the seeded tomorrow-morning meeting
    assert events[-1]["type"] == "done"


# ── 2. book ──────────────────────────────────────────────────────────────────
def test_review_book_event():
    async def go():
        cal, ctx, prov = await _setup()
        before = len(_accepted_local(cal))
        events = await _turn(prov, cal, ctx, "book a 30-min intro with Sarah tomorrow afternoon")
        return cal, before, events

    cal, before, events = _run(go())
    assert "find_available_slots" in _tool_names(events)
    assert "create_booking" in _tool_names(events)
    accepted = _accepted_local(cal)
    assert len(accepted) == before + 1
    assert any(name == "Sarah" for _, _, name in accepted)
    result = next(e["result"] for e in events if e["type"] == "tool_result" and e["name"] == "create_booking")
    assert result.get("booked") is True


# ── 3. cancel ────────────────────────────────────────────────────────────────
def test_review_cancel_event():
    async def go():
        cal, ctx, prov = await _setup()
        events = await _turn(prov, cal, ctx, "cancel my 3pm meeting")
        return cal, events

    cal, events = _run(go())
    assert "cancel_booking" in _tool_names(events)
    # the 3pm (15:00) booking is no longer accepted
    assert all((h, m) != (15, 0) for h, m, _ in _accepted_local(cal))
    cancelled = [b for b in cal._bookings if b["status"] == "cancelled"]
    assert len(cancelled) == 1


# ── 4. reschedule ────────────────────────────────────────────────────────────
def test_review_reschedule_event():
    async def go():
        cal, ctx, prov = await _setup()
        events = await _turn(prov, cal, ctx, "move my 3pm to later today")
        return cal, events

    cal, events = _run(go())
    assert "reschedule_booking" in _tool_names(events)
    times = [(h, m) for h, m, _ in _accepted_local(cal)]
    assert (15, 0) not in times          # no longer at 3:00
    assert (15, 30) in times             # moved to the next slot, 3:30


# ── safety: review mode never invents an email for a LIVE calendar write ─────
def test_review_book_live_requires_email_no_synth():
    """Against a live cal.com client, a book request with no email must ask for it
    rather than synthesising an example.com address — and must not create anything."""
    created = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/slots"):
            return httpx.Response(200, json={"status": "success", "data": {
                "2026-06-16": [{"start": "2026-06-16T13:00:00-04:00"}],
            }})
        if path.endswith("/bookings") and request.method == "POST":
            created["n"] += 1
            return httpx.Response(200, json={"status": "success", "data": {"uid": "x"}})
        return httpx.Response(200, json={"status": "success", "data": []})

    async def go():
        cal = CalComClient("KEY", transport=httpx.MockTransport(handler))
        ctx = SessionContext(
            time_zone="America/New_York", user_name="DereK", user_email="d@e.com",
            event_types=[EventType(id=1, title="30 min meeting", slug="30min", length_minutes=30, hidden=False)],
        )
        prov = NoneProvider(clock=_clock)
        events = [ev async for ev in prov.run_turn([], "book a 30-min intro with Sarah tomorrow afternoon", ctx=ctx, cal=cal)]
        await cal.aclose()
        return events

    events = _run(go())
    assert created["n"] == 0  # nothing booked
    assert "create_booking" not in _tool_names(events)
    text = "".join(e["text"] for e in events if e["type"] == "text").lower()
    assert "email" in text
    assert "example.com" not in text


# ── all four run without raising ─────────────────────────────────────────────
def test_review_all_workflows_complete():
    async def go():
        for cmd in (
            "what's on my calendar tomorrow",
            "book a 30-min intro with Sarah tomorrow afternoon",
            "move my 3pm to later today",
            "cancel my 3pm meeting",
        ):
            cal, ctx, prov = await _setup()
            events = await _turn(prov, cal, ctx, cmd)
            assert events[-1]["type"] == "done"
            assert not any(e["type"] == "error" for e in events)

    _run(go())
