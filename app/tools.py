"""Claude tool definitions + dispatch to the cal.com client.

The assistant reasons in natural language; these tools are the only way it can
touch the real calendar. Each returns a compact, already-localised JSON result
so the model never has to parse raw API payloads or juggle timezones.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from .calcom import CalComClient, CalComError, EventType


@dataclass(slots=True)
class SessionContext:
    """Per-session facts the tools need but the model shouldn't have to supply."""

    time_zone: str
    user_name: str
    user_email: str
    event_types: list[EventType] = field(default_factory=list)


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
                    "description": "Which bookings to return. Defaults to upcoming.",
                }
            },
            "required": [],
        },
    },
    {
        "name": "create_booking",
        "description": (
            "Book a new event at an exact available slot. Only call after confirming the "
            "details with the user and after the attendee's name and email are known. The "
            "`start` must be a value returned by find_available_slots."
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
            },
            "required": ["event_type_id", "start", "attendee_name", "attendee_email"],
        },
    },
    {
        "name": "cancel_booking",
        "description": "Cancel an existing booking by its uid. Confirm with the user before calling.",
        "input_schema": {
            "type": "object",
            "properties": {
                "booking_uid": {"type": "string", "description": "uid of the booking (from list_bookings)."},
                "reason": {"type": "string", "description": "Optional cancellation reason."},
            },
            "required": ["booking_uid"],
        },
    },
    {
        "name": "reschedule_booking",
        "description": (
            "Move an existing booking to a new time. The new `start` must come from "
            "find_available_slots for that booking's event type. Confirm before calling. "
            "Note: rescheduling produces a new uid."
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
            },
            "required": ["booking_uid", "new_start"],
        },
    },
]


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


async def dispatch(name: str, tool_input: dict[str, Any], *, client: CalComClient, ctx: SessionContext) -> dict[str, Any]:
    """Execute a tool call and return a JSON-serialisable result (errors included)."""
    try:
        handler = _HANDLERS.get(name)
        if handler is None:
            return {"error": f"Unknown tool: {name}"}
        return await handler(tool_input, client, ctx)
    except CalComError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # defensive: never crash the agent loop on a bad arg
        return {"error": f"{type(exc).__name__}: {exc}"}


# ── individual handlers ──────────────────────────────────────────────────────
async def _find_available_slots(args: dict[str, Any], client: CalComClient, ctx: SessionContext) -> dict[str, Any]:
    event_type_id = int(args["event_type_id"])
    tz = ZoneInfo(ctx.time_zone)
    start_local = datetime.strptime(args["date_from"], "%Y-%m-%d").replace(tzinfo=tz)
    # end is exclusive in the API; add a day so date_to is inclusive.
    end_local = datetime.strptime(args["date_to"], "%Y-%m-%d").replace(tzinfo=tz) + timedelta(days=1)

    raw = await client.get_slots(
        event_type_id=event_type_id,
        start=start_local.isoformat(),
        end=end_local.isoformat(),
        time_zone=ctx.time_zone,
    )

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


async def _list_bookings(args: dict[str, Any], client: CalComClient, ctx: SessionContext) -> dict[str, Any]:
    filt = args.get("filter", "upcoming")
    status = None if filt == "all" else [filt]
    bookings = await client.list_bookings(status=status)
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
