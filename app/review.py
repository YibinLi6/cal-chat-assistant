"""Rule-based interpreter for the no-LLM review mode.

No language model: a small, deterministic parser maps the four required workflows
(list / book / cancel / reschedule) onto the *same* cal.com tools and dispatch the
LLM providers use, and emits the *same* event stream. Good enough for a reviewer to
exercise the app end-to-end against the in-memory mock calendar with zero API keys.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, AsyncIterator
from zoneinfo import ZoneInfo

from .calcom import CalComClient
from .tools import SessionContext, dispatch

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


@dataclass(slots=True)
class Intent:
    kind: str  # list | book | cancel | reschedule | help
    date: Any = None  # datetime.date | None  (primary day)
    times: list[tuple[int, int]] = field(default_factory=list)  # (hour, minute), in order mentioned
    part_of_day: str | None = None
    name: str | None = None
    email: str | None = None
    duration: int | None = None
    later: bool = False


# ── parsing ──────────────────────────────────────────────────────────────────
def parse(text: str, now: datetime) -> Intent:
    t = text.lower()
    if any(k in t for k in ("cancel", "delete", "remove", "drop")) and "reschedul" not in t:
        kind = "cancel"
    elif any(k in t for k in ("reschedule", "move", "push", "shift", "change")):
        kind = "reschedule"
    elif any(k in t for k in ("book", "set up", "setup", "create", "arrange", "intro", "new meeting")):
        kind = "book"
    elif any(k in t for k in ("what", "calendar", "schedule", "agenda", "list", "upcoming", "do i have", "my day", "my week")):
        kind = "list"
    else:
        kind = "help"

    return Intent(
        kind=kind,
        date=_resolve_date(t, now),
        times=_resolve_times(t),
        part_of_day=_part_of_day(t),
        name=_name(text),
        email=_email(text),
        duration=_duration(t),
        later="later" in t,
    )


def _resolve_date(t: str, now: datetime):
    if "today" in t or "later today" in t:
        return now.date()
    if "tomorrow" in t:
        return (now + timedelta(days=1)).date()
    for i, wd in enumerate(_WEEKDAYS):
        if wd in t:
            ahead = (i - now.weekday()) % 7
            if ahead == 0:
                ahead = 7  # the *next* occurrence
            return (now + timedelta(days=ahead)).date()
    return None


def _resolve_times(t: str) -> list[tuple[int, int]]:
    out = []
    for m in re.finditer(r"\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)\b", t):
        hour = int(m.group(1)) % 12
        if m.group(3).startswith("p"):
            hour += 12
        out.append((hour, int(m.group(2) or 0)))
    return out


def _part_of_day(t: str) -> str | None:
    if "morning" in t:
        return "morning"
    if "afternoon" in t:
        return "afternoon"
    if "evening" in t or "tonight" in t:
        return "evening"
    return None


def _duration(t: str) -> int | None:
    m = re.search(r"(\d+)\s*-?\s*(?:min|minute|mins)", t)
    if m:
        return int(m.group(1))
    if re.search(r"\b(?:an?\s+)?hour\b", t):
        return 60
    return None


def _name(text: str) -> str | None:
    m = re.search(r"\bwith\s+([A-Za-z][A-Za-z.\-]*(?:\s+[A-Z][A-Za-z.\-]*)?)", text)
    if not m:
        return None
    stop = {"tomorrow", "today", "this", "next", "at", "on", "in", "for", "the", "a", "an",
            "afternoon", "morning", "evening", "tonight", "me"}
    toks = [tok for tok in m.group(1).split() if tok.lower() not in stop]
    return " ".join(toks[:2]) or None


def _email(text: str) -> str | None:
    m = re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", text)
    return m.group(0) if m else None


# ── entry point ──────────────────────────────────────────────────────────────
async def handle(text: str, *, ctx: SessionContext, cal: CalComClient, now: datetime) -> AsyncIterator[dict[str, Any]]:
    intent = parse(text, now)
    handlers = {
        "list": _do_list,
        "book": _do_book,
        "cancel": _do_cancel,
        "reschedule": _do_reschedule,
        "help": _do_help,
    }
    async for ev in handlers[intent.kind](intent, ctx, cal, now):
        yield ev


# ── workflow handlers ────────────────────────────────────────────────────────
async def _do_list(intent: Intent, ctx, cal, now) -> AsyncIterator[dict[str, Any]]:
    args = {"filter": "upcoming"}
    yield {"type": "tool_call", "name": "list_bookings", "input": args}
    result = await dispatch("list_bookings", args, client=cal, ctx=ctx)
    yield {"type": "tool_result", "name": "list_bookings", "result": result}

    bookings = result.get("bookings", [])
    tz = ZoneInfo(ctx.time_zone)
    if intent.date:
        bookings = [b for b in bookings if _local(b["start"], tz).date() == intent.date]
        scope = _day_phrase(intent.date, now)
    else:
        scope = "coming up"

    if not bookings:
        yield {"type": "text", "text": f"You have nothing {scope}."}
        return
    lines = [f"Here's what you have {scope}:"]
    for b in bookings:
        who = ", ".join(a["name"] for a in b["attendees"] if a.get("name")) or "—"
        lines.append(f"• {b['when']} — {b['title']} (with {who})")
    yield {"type": "text", "text": "\n".join(lines)}


async def _do_book(intent: Intent, ctx, cal, now) -> AsyncIterator[dict[str, Any]]:
    if not intent.name:
        yield {"type": "text", "text": "Who is the meeting with? Tell me a name (and email if you have it), e.g. \"book a 30-min intro with Sarah tomorrow afternoon\"."}
        return

    et = _event_type(ctx, intent.duration)
    target_date = intent.date or (now + timedelta(days=1)).date()
    notes = []
    if not intent.date:
        notes.append("assuming tomorrow")

    slots_args = {"event_type_id": et.id, "date_from": target_date.isoformat(), "date_to": target_date.isoformat()}
    yield {"type": "tool_call", "name": "find_available_slots", "input": slots_args}
    slots = await dispatch("find_available_slots", slots_args, client=cal, ctx=ctx)
    yield {"type": "tool_result", "name": "find_available_slots", "result": slots}

    chosen = _pick_slot(slots, ctx.time_zone, want_time=intent.times[0] if intent.times else None, part=intent.part_of_day)
    if not chosen:
        yield {"type": "text", "text": f"There are no open {intent.part_of_day or ''} slots on {_day_phrase(target_date, now)}.".replace("  ", " ")}
        return

    # Never invent a placeholder attendee email for a real calendar write — only the
    # in-memory mock gets a synthesised address.
    if intent.email:
        email = intent.email
    elif isinstance(cal, CalComClient):
        yield {"type": "text", "text": f"I can find a slot, but I need {intent.name}'s email address to book it on your live calendar. What is it?"}
        return
    else:
        email = _synth_email(intent.name)
        notes.append(f"used {email}")
    book_args = {
        "event_type_id": et.id,
        "start": chosen["start"],
        "attendee_name": intent.name,
        "attendee_email": email,
    }
    yield {"type": "tool_call", "name": "create_booking", "input": book_args}
    result = await dispatch("create_booking", book_args, client=cal, ctx=ctx)
    yield {"type": "tool_result", "name": "create_booking", "result": result}

    if result.get("error"):
        yield {"type": "text", "text": f"I couldn't book that: {result['error']}"}
        return
    note = f" ({'; '.join(notes)})" if notes else ""
    yield {"type": "text", "text": f"Booked — {et.title} with {intent.name} on {result['when']}{note}.\nMeeting link: {result.get('meeting_url')}"}


async def _do_cancel(intent: Intent, ctx, cal, now) -> AsyncIterator[dict[str, Any]]:
    bookings, list_events = await _upcoming(ctx, cal)
    for ev in list_events:
        yield ev
    target = _match_booking(bookings, intent, ctx.time_zone)
    if not target:
        yield {"type": "text", "text": _no_match_text(bookings, intent, "cancel")}
        return

    # Review mode is deterministic and mock-only, so it dispatches without the
    # confirmation handshake (that gate guards the LLM path against a live calendar).
    args = {"booking_uid": target["uid"], "reason": "cancelled via assistant"}
    yield {"type": "tool_call", "name": "cancel_booking", "input": args}
    result = await dispatch("cancel_booking", args, client=cal, ctx=ctx)
    yield {"type": "tool_result", "name": "cancel_booking", "result": result}
    if result.get("error"):
        yield {"type": "text", "text": f"I couldn't cancel that: {result['error']}"}
        return
    yield {"type": "text", "text": f"Cancelled your {target['when']} — {target['title']}."}


async def _do_reschedule(intent: Intent, ctx, cal, now) -> AsyncIterator[dict[str, Any]]:
    bookings, list_events = await _upcoming(ctx, cal)
    for ev in list_events:
        yield ev
    target = _match_booking(bookings, intent, ctx.time_zone)
    if not target:
        yield {"type": "text", "text": _no_match_text(bookings, intent, "reschedule")}
        return

    tz = ZoneInfo(ctx.time_zone)
    cur = _local(target["start"], tz)
    et = _event_type_for_minutes(ctx, target.get("duration_minutes") or target.get("duration"))
    new_date = intent.date or cur.date()
    # "later today" / no explicit new time → first slot strictly after the current time.
    after = None
    new_time = intent.times[1] if len(intent.times) > 1 else None
    if new_time is None and (intent.later or new_date == cur.date()):
        after = cur

    slots_args = {
        "event_type_id": et.id,
        "date_from": new_date.isoformat(),
        "date_to": new_date.isoformat(),
        "booking_uid_to_reschedule": target["uid"],
    }
    yield {"type": "tool_call", "name": "find_available_slots", "input": slots_args}
    slots = await dispatch("find_available_slots", slots_args, client=cal, ctx=ctx)
    yield {"type": "tool_result", "name": "find_available_slots", "result": slots}

    chosen = _pick_slot(slots, ctx.time_zone, want_time=new_time, part=intent.part_of_day, after=after)
    if not chosen:
        yield {"type": "text", "text": f"There are no open slots {_day_phrase(new_date, now)} to move it to."}
        return

    args = {"booking_uid": target["uid"], "new_start": chosen["start"], "reason": "rescheduled via assistant"}
    yield {"type": "tool_call", "name": "reschedule_booking", "input": args}
    result = await dispatch("reschedule_booking", args, client=cal, ctx=ctx)
    yield {"type": "tool_result", "name": "reschedule_booking", "result": result}
    if result.get("error"):
        yield {"type": "text", "text": f"I couldn't reschedule that: {result['error']}"}
        return
    yield {"type": "text", "text": f"Moved your meeting from {target['when']} to {result['when']}."}


async def _do_help(intent: Intent, ctx, cal, now) -> AsyncIterator[dict[str, Any]]:
    yield {
        "type": "text",
        "text": (
            "I'm in **review mode** (no language model). I understand simple scheduling commands:\n"
            "• \"what's on my calendar tomorrow\"\n"
            "• \"book a 30-min intro with Sarah tomorrow afternoon\"\n"
            "• \"move my 3pm to later today\"\n"
            "• \"cancel my 3pm meeting\"\n\n"
            "For full natural conversation, set LLM_PROVIDER to `anthropic` or `openai_compatible`."
        ),
    }


# ── shared helpers ───────────────────────────────────────────────────────────
async def _upcoming(ctx, cal) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    args = {"filter": "upcoming"}
    result = await dispatch("list_bookings", args, client=cal, ctx=ctx)
    events = [
        {"type": "tool_call", "name": "list_bookings", "input": args},
        {"type": "tool_result", "name": "list_bookings", "result": result},
    ]
    return result.get("bookings", []), events


def _match_booking(bookings: list[dict[str, Any]], intent: Intent, time_zone: str):
    tz = ZoneInfo(time_zone)
    want = intent.times[0] if intent.times else None
    candidates = bookings
    if intent.date:
        candidates = [b for b in candidates if _local(b["start"], tz).date() == intent.date]
    if want:
        h, m = want
        candidates = [b for b in candidates if _local(b["start"], tz).hour == h and _local(b["start"], tz).minute == m]
    if len(candidates) == 1:
        return candidates[0]
    if want and candidates:  # tie-break: earliest matching time
        return sorted(candidates, key=lambda b: b["start"])[0]
    if not want and len(bookings) == 1:
        return bookings[0]
    return None


def _no_match_text(bookings, intent: Intent, verb: str) -> str:
    when = ""
    if intent.times:
        h, m = intent.times[0]
        when = f" at {_fmt_hm(h, m)}"
    if not bookings:
        return f"You have nothing upcoming to {verb}."
    lines = [f"I couldn't find a booking{when} to {verb}. Here's what's upcoming:"]
    for b in bookings:
        lines.append(f"• {b['when']} — {b['title']}")
    lines.append("Tell me which one (e.g. by its time).")
    return "\n".join(lines)


def _pick_slot(slots: dict[str, Any], time_zone: str, *, want_time=None, part=None, after=None):
    tz = ZoneInfo(time_zone)
    flat = []
    for day in slots.get("days", []):
        for s in day["slots"]:
            flat.append((_local(s["start"], tz), s))
    flat.sort(key=lambda x: x[0])
    if want_time is not None:
        h, m = want_time
        for dt, s in flat:
            if dt.hour == h and dt.minute == m:
                return s
    if after is not None:
        flat = [(dt, s) for dt, s in flat if dt > after]
    if part is not None:
        rng = {"morning": (0, 12), "afternoon": (12, 17), "evening": (17, 24)}[part]
        flat = [(dt, s) for dt, s in flat if rng[0] <= dt.hour < rng[1]]
    return flat[0][1] if flat else None


def _event_type(ctx: SessionContext, minutes: int | None):
    if minutes:
        match = next((e for e in ctx.event_types if e.length_minutes == minutes), None)
        if match:
            return match
    return ctx.event_types[0]


def _event_type_for_minutes(ctx: SessionContext, minutes: int | None):
    return _event_type(ctx, minutes)


def _local(iso: str, tz: ZoneInfo) -> datetime:
    return datetime.fromisoformat(iso.replace("Z", "+00:00")).astimezone(tz)


def _day_phrase(d, now: datetime) -> str:
    if d == now.date():
        return "today"
    if d == (now + timedelta(days=1)).date():
        return "tomorrow"
    return "on " + d.strftime("%a, %b %-d")


def _fmt_hm(h: int, m: int) -> str:
    suffix = "AM" if h < 12 else "PM"
    hour12 = h % 12 or 12
    return f"{hour12}:{m:02d} {suffix}"


def _synth_email(name: str) -> str:
    first = re.sub(r"[^a-z]", "", name.lower().split()[0]) or "guest"
    return f"{first}@example.com"
