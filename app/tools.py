"""Claude tool definitions + dispatch to the cal.com client.

The assistant reasons in natural language; these tools are the only way it can
touch the real calendar. Each returns a compact, already-localised JSON result
so the model never has to parse raw API payloads or juggle timezones.
"""
from __future__ import annotations

import re
import secrets
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

_DATE_ONLY = re.compile(r"\s*\d{4}-\d{2}-\d{2}\s*$")

from .calcom import CalComClient, CalComError, EventType


@dataclass(slots=True)
class SessionContext:
    """Per-session facts the tools need but the model shouldn't have to supply."""

    time_zone: str
    user_name: str
    user_email: str
    event_types: list[EventType] = field(default_factory=list)


# ── Server-side confirmation for calendar mutations ──────────────────────────
# A real two-step approval, not a flag the model can fabricate: the server issues an
# unguessable token on the first call and only performs the action when that exact
# token comes back on a LATER turn. A token can only confirm the *identical* action
# (the key below covers every field that affects the calendar or the email invite), and
# a token issued this turn can't be consumed this turn — so a confirmation can only land
# after the user has had a chance to respond, never auto-confirmed inside one agent loop.
def _canon_int(v: Any) -> Any:
    """Treat "30" and 30 as the same id."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return v


def _canon_text(v: Any) -> Any:
    """Trim and collapse internal whitespace so trivial spacing differences don't differ."""
    return re.sub(r"\s+", " ", str(v).strip()) if v is not None else None


def _canon_email(v: Any) -> Any:
    return str(v).strip().lower() if v is not None else None


def _canon_dt(v: Any) -> Any:
    """Reduce equivalent ISO datetimes to one canonical UTC form (e.g. a -04:00 offset and
    the matching ``Z`` value compare equal). Non-parsable values pass through unchanged."""
    if not isinstance(v, str):
        return v
    try:
        dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
    except ValueError:
        return v
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo("UTC"))
    return dt.astimezone(ZoneInfo("UTC")).isoformat()


def _confirm_key(name: str, tool_input: dict[str, Any]) -> tuple[Any, ...]:
    """A stable identity for the *exact* action, so a token can't confirm a different one.

    Includes everything that changes the booking or the invite the attendee receives (so a
    token for "create at 2pm for ada@ as Ada" won't confirm the same slot/email under a
    different name, notes, or guest list), with values normalised to their canonical form
    so an equivalent re-call (email case, whitespace, ``Z`` vs offset, "30" vs 30) doesn't
    needlessly demand a fresh confirmation.
    """
    if name == "create_booking":
        guests = tuple(sorted(_canon_email(g) for g in (tool_input.get("guests") or [])))
        return (
            name,
            _canon_int(tool_input.get("event_type_id")),
            _canon_dt(tool_input.get("start")),
            _canon_text(tool_input.get("attendee_name")),
            _canon_email(tool_input.get("attendee_email")),
            _canon_text(tool_input.get("notes")),
            guests,
        )
    if name == "reschedule_booking":
        return (name, tool_input.get("booking_uid"), _canon_dt(tool_input.get("new_start")), _canon_text(tool_input.get("reason")))
    return (name, tool_input.get("booking_uid"), _canon_text(tool_input.get("reason")))


class ConfirmationStore:
    """Per-conversation store of pending confirmation tokens.

    Tokens persist until consumed (or the conversation is reset), so an intervening
    clarification turn between "are you sure?" and "yes" doesn't invalidate the pending
    confirmation. A token only becomes consumable on a turn *after* the one it was issued
    in, which is what enforces the two-step, user-in-the-loop guarantee.
    """

    _MAX_PENDING = 32  # bound memory; drop the oldest beyond this

    def __init__(self) -> None:
        self._pending: dict[str, tuple[tuple[Any, ...], int]] = {}  # token -> (key, issued_turn)
        self._turn = 0

    def begin_turn(self) -> None:
        """Advance the turn counter. Call once at the start of each user turn."""
        self._turn += 1

    def issue(self, name: str, tool_input: dict[str, Any]) -> str:
        token = secrets.token_urlsafe(8)
        self._pending[token] = (_confirm_key(name, tool_input), self._turn)
        if len(self._pending) > self._MAX_PENDING:
            oldest = min(self._pending, key=lambda t: self._pending[t][1])
            del self._pending[oldest]
        return token

    def consume(self, name: str, tool_input: dict[str, Any]) -> bool:
        token = tool_input.get("confirmation_token")
        if not token:
            return False
        entry = self._pending.get(token)
        if entry is None:
            return False
        key, issued_turn = entry
        if issued_turn < self._turn and key == _confirm_key(name, tool_input):
            del self._pending[token]
            return True
        return False


# ── Tool schemas advertised to Claude ───────────────────────────────────────
TOOLS: list[dict[str, Any]] = [
    {
        "name": "find_available_slots",
        "description": (
            "Find open booking slots for one of the user's event types over a date "
            "range. Always call this before offering or booking a time — never invent "
            "availability. Returns slots already converted to the user's timezone, each "
            "with an exact `start` value to pass to create_booking/reschedule_booking."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "event_type_id": {
                    "type": "integer",
                    "description": "ID of the event type to check (see the event types in context).",
                },
                "date_from": {
                    "type": "string",
                    "description": "First day to search, inclusive, as YYYY-MM-DD (user's local date).",
                },
                "date_to": {
                    "type": "string",
                    "description": "Last day to search, inclusive, as YYYY-MM-DD. Use the same as date_from for a single day.",
                },
                "booking_uid_to_reschedule": {
                    "type": "string",
                    "description": (
                        "Optional. When finding a new time for an EXISTING booking you're about "
                        "to reschedule, pass that booking's uid here so its current slot is "
                        "treated as free instead of busy."
                    ),
                },
            },
            "required": ["event_type_id", "date_from", "date_to"],
        },
    },
    {
        "name": "list_bookings",
        "description": (
            "List the user's bookings. Use this to answer 'what's on my calendar' and to "
            "find the booking a user wants to cancel or reschedule. Returns each booking's "
            "uid (needed for cancel/reschedule), title, attendees, and localised times."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "filter": {
                    "type": "string",
                    "enum": ["upcoming", "past", "cancelled", "all"],
                    "description": "Which bookings to return by status. Defaults to upcoming.",
                },
                "after_start": {
                    "type": "string",
                    "description": "Only bookings starting on/after this time. A bare YYYY-MM-DD is the start of that day in the owner's timezone (or pass a full ISO 8601 datetime). Narrows the query server-side — prefer this over fetching everything.",
                },
                "before_end": {
                    "type": "string",
                    "description": "Only bookings ending before this time. A bare YYYY-MM-DD covers the whole of that day in the owner's timezone (resolved to the next local midnight, exclusive); or pass a full ISO 8601 datetime.",
                },
                "attendee_name": {
                    "type": "string",
                    "description": "Filter to bookings whose attendee name matches (server-side).",
                },
                "attendee_email": {
                    "type": "string",
                    "description": "Filter to bookings with this attendee email.",
                },
                "event_type_id": {
                    "type": "integer",
                    "description": "Filter to a single event type id.",
                },
            },
            "required": [],
        },
    },
    {
        "name": "create_booking",
        "description": (
            "Book a new event at an exact available slot. The `start` must be a value "
            "returned by find_available_slots, and you need the attendee's name and email. "
            "The server REQUIRES a confirmation round-trip: call once WITHOUT "
            "confirmation_token to get a summary + token, relay the details to the user, and "
            "only after they agree (on a later message) call again with that confirmation_token."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "event_type_id": {"type": "integer", "description": "ID of the event type to book."},
                "start": {
                    "type": "string",
                    "description": "Exact `start` value from find_available_slots (ISO 8601 with offset).",
                },
                "attendee_name": {"type": "string", "description": "Full name of the invitee."},
                "attendee_email": {"type": "string", "description": "Email address of the invitee."},
                "notes": {
                    "type": "string",
                    "description": "Optional agenda / notes shown on the invite.",
                },
                "guests": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional additional guest email addresses.",
                },
                "confirmation_token": {
                    "type": "string",
                    "description": "The token from the server's needs_confirmation reply. Only include it after the user has explicitly confirmed.",
                },
            },
            "required": ["event_type_id", "start", "attendee_name", "attendee_email"],
        },
    },
    {
        "name": "cancel_booking",
        "description": (
            "Cancel an existing booking by its uid. The server REQUIRES a confirmation "
            "round-trip: call once WITHOUT confirmation_token to get a summary + token, relay "
            "it to the user, and only after they agree (on a later message) call again with "
            "that confirmation_token."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "booking_uid": {"type": "string", "description": "uid of the booking (from list_bookings)."},
                "reason": {"type": "string", "description": "Optional cancellation reason."},
                "confirmation_token": {
                    "type": "string",
                    "description": "The token from the server's needs_confirmation reply. Only include it after the user has explicitly confirmed.",
                },
            },
            "required": ["booking_uid"],
        },
    },
    {
        "name": "reschedule_booking",
        "description": (
            "Move an existing booking to a new time. The new `start` must come from "
            "find_available_slots for that booking's event type. The server REQUIRES a "
            "confirmation round-trip: call once WITHOUT confirmation_token to get a summary + "
            "token, relay it to the user, and only after they agree (on a later message) call "
            "again with that confirmation_token. Note: rescheduling produces a new uid."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "booking_uid": {"type": "string", "description": "uid of the booking to move."},
                "new_start": {
                    "type": "string",
                    "description": "Exact `start` value from find_available_slots (ISO 8601 with offset).",
                },
                "reason": {"type": "string", "description": "Optional reschedule reason."},
                "confirmation_token": {
                    "type": "string",
                    "description": "The token from the server's needs_confirmation reply. Only include it after the user has explicitly confirmed.",
                },
            },
            "required": ["booking_uid", "new_start"],
        },
    },
]

# Calendar-mutating tools that require the two-step server-side confirmation above.
_CONFIRM_REQUIRED = {"create_booking", "cancel_booking", "reschedule_booking"}


def openai_tools() -> list[dict[str, Any]]:
    """The same tools in OpenAI's function-calling schema (a thin re-shape of TOOLS)."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in TOOLS
    ]


async def dispatch(
    name: str,
    tool_input: dict[str, Any],
    *,
    client: CalComClient,
    ctx: SessionContext,
    confirmations: ConfirmationStore | None = None,
) -> dict[str, Any]:
    """Execute a tool call and return a JSON-serialisable result (errors included).

    When ``confirmations`` is supplied (the LLM agent path), calendar mutations are
    gated by a real two-step token handshake — enforced here, not by the prompt. When
    it's ``None`` (the deterministic, mock-only review path / unit tests), the action
    runs directly.
    """
    try:
        handler = _HANDLERS.get(name)
        if handler is None:
            return {"error": f"Unknown tool: {name}"}
        # Server-side approval: a mutation only runs once a server-issued token from a
        # PRIOR turn comes back. A first call (or a same-turn retry) issues a fresh token
        # and makes no change.
        if confirmations is not None and name in _CONFIRM_REQUIRED:
            if not confirmations.consume(name, tool_input):
                return _confirmation_request(name, tool_input, confirmations)
        return await handler(tool_input, client, ctx)
    except CalComError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # defensive: never crash the agent loop on a bad arg
        return {"error": f"{type(exc).__name__}: {exc}"}


_CONFIRM_VERB = {
    "create_booking": "create",
    "cancel_booking": "cancel",
    "reschedule_booking": "reschedule",
}


def _confirmation_request(name: str, tool_input: dict[str, Any], confirmations: ConfirmationStore) -> dict[str, Any]:
    """Result returned when a mutation is requested without a valid confirmation token.

    No calendar change is made: the server issues a fresh token, which only becomes
    usable after the user has had a turn to respond. The caller must surface the action
    to the user and, once they explicitly agree, re-issue the same call with this token.
    """
    token = confirmations.issue(name, tool_input)
    verb = _CONFIRM_VERB.get(name, "change")
    return {
        "needs_confirmation": True,
        "action": name,
        "booking_uid": tool_input.get("booking_uid"),
        "confirmation_token": token,
        "message": (
            f"Confirmation required before I {verb} this. Tell the user exactly what will "
            f"change and wait for their explicit go-ahead, then call {name} again with "
            f"confirmation_token=\"{token}\". Do not confirm on the user's behalf."
        ),
    }


# ── individual handlers ──────────────────────────────────────────────────────
async def _find_available_slots(args: dict[str, Any], client: CalComClient, ctx: SessionContext) -> dict[str, Any]:
    event_type_id = int(args["event_type_id"])
    tz = ZoneInfo(ctx.time_zone)
    start_local = datetime.strptime(args["date_from"], "%Y-%m-%d").replace(tzinfo=tz)
    # end is exclusive in the API; add a day so date_to is inclusive.
    end_local = datetime.strptime(args["date_to"], "%Y-%m-%d").replace(tzinfo=tz) + timedelta(days=1)

    slots_kwargs: dict[str, Any] = {
        "event_type_id": event_type_id,
        "start": start_local.isoformat(),
        "end": end_local.isoformat(),
        "time_zone": ctx.time_zone,
    }
    if args.get("booking_uid_to_reschedule"):
        slots_kwargs["booking_uid_to_reschedule"] = args["booking_uid_to_reschedule"]
    raw = await client.get_slots(**slots_kwargs)

    et = _event_type(ctx, event_type_id)
    days: list[dict[str, Any]] = []
    total = 0
    for date in sorted(raw):
        slots = raw[date]
        if not slots:
            continue
        labelled = [{"start": s["start"], "label": _time_label(s["start"], tz)} for s in slots]
        total += len(labelled)
        weekday = datetime.strptime(date, "%Y-%m-%d").strftime("%A")
        days.append({"date": date, "weekday": weekday, "slots": labelled})

    return {
        "event_type": et.title if et else f"event type {event_type_id}",
        "duration_minutes": et.length_minutes if et else None,
        "time_zone": ctx.time_zone,
        "total_slots": total,
        "days": days,
    }


def _local_bound(value: str, tz: ZoneInfo, *, end: bool) -> str:
    """Resolve a list-bookings time bound in the *owner's* timezone.

    A bare ``YYYY-MM-DD`` means a local calendar day, anchored in ``tz`` — not UTC
    midnight, which would land on the wrong local day. ``after_start`` → that local
    midnight; ``before_end`` → the *next* local midnight (an exclusive upper bound), so
    the whole day is covered with no last-second / cross-midnight gap. A value that
    already carries a time/offset is passed through untouched (the client normalises it).
    """
    if not _DATE_ONLY.match(value):
        return value
    d = datetime.strptime(value.strip(), "%Y-%m-%d").date()
    if end:
        d += timedelta(days=1)  # next local midnight, exclusive
    return datetime.combine(d, time(0, 0, 0), tzinfo=tz).isoformat()


async def _list_bookings(args: dict[str, Any], client: CalComClient, ctx: SessionContext) -> dict[str, Any]:
    filt = args.get("filter", "upcoming")
    status = None if filt == "all" else [filt]
    tz = ZoneInfo(ctx.time_zone)
    kwargs: dict[str, Any] = {}
    if args.get("after_start"):
        kwargs["after_start"] = _local_bound(str(args["after_start"]), tz, end=False)
    if args.get("before_end"):
        kwargs["before_end"] = _local_bound(str(args["before_end"]), tz, end=True)
    for key in ("attendee_name", "attendee_email"):
        if args.get(key):
            kwargs[key] = args[key]
    if args.get("event_type_id") is not None:
        kwargs["event_type_id"] = int(args["event_type_id"])
    bookings = await client.list_bookings(status=status, **kwargs)
    tz = ZoneInfo(ctx.time_zone)
    return {
        "filter": filt,
        "count": len(bookings),
        "bookings": [_booking_summary(b, tz) for b in bookings],
    }


async def _create_booking(args: dict[str, Any], client: CalComClient, ctx: SessionContext) -> dict[str, Any]:
    data = await client.create_booking(
        event_type_id=int(args["event_type_id"]),
        start=args["start"],
        attendee_name=args["attendee_name"],
        attendee_email=args["attendee_email"],
        attendee_time_zone=ctx.time_zone,
        notes=args.get("notes"),
        guests=args.get("guests"),
    )
    return {"booked": True, **_booking_summary(data, ZoneInfo(ctx.time_zone))}


async def _cancel_booking(args: dict[str, Any], client: CalComClient, ctx: SessionContext) -> dict[str, Any]:
    data = await client.cancel_booking(args["booking_uid"], args.get("reason"))
    return {"cancelled": True, "uid": data.get("uid", args["booking_uid"]), "status": data.get("status")}


async def _reschedule_booking(args: dict[str, Any], client: CalComClient, ctx: SessionContext) -> dict[str, Any]:
    data = await client.reschedule_booking(args["booking_uid"], args["new_start"], args.get("reason"))
    return {"rescheduled": True, **_booking_summary(data, ZoneInfo(ctx.time_zone))}


_HANDLERS = {
    "find_available_slots": _find_available_slots,
    "list_bookings": _list_bookings,
    "create_booking": _create_booking,
    "cancel_booking": _cancel_booking,
    "reschedule_booking": _reschedule_booking,
}


# ── formatting helpers ───────────────────────────────────────────────────────
def _event_type(ctx: SessionContext, event_type_id: int) -> EventType | None:
    return next((et for et in ctx.event_types if et.id == event_type_id), None)


def _parse(iso: str) -> datetime:
    """Parse an ISO 8601 string, tolerating a trailing 'Z'."""
    return datetime.fromisoformat(iso.replace("Z", "+00:00"))


def _time_label(iso: str, tz: ZoneInfo) -> str:
    return _parse(iso).astimezone(tz).strftime("%-I:%M %p")


def _datetime_label(iso: str, tz: ZoneInfo) -> str:
    return _parse(iso).astimezone(tz).strftime("%a, %b %-d, %Y at %-I:%M %p %Z")


def _booking_summary(b: dict[str, Any], tz: ZoneInfo) -> dict[str, Any]:
    attendees = [
        {"name": a.get("name"), "email": a.get("email")}
        for a in b.get("attendees", [])
    ]
    start = b.get("start")
    return {
        "uid": b.get("uid"),
        "title": b.get("title"),
        "status": b.get("status"),
        "when": _datetime_label(start, tz) if start else None,
        "start": start,
        "duration_minutes": b.get("duration"),
        "attendees": attendees,
        "meeting_url": b.get("meetingUrl") or b.get("location"),
    }
