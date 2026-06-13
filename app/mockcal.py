"""In-memory mock of the cal.com client for the no-credential review mode.

Implements the same async surface as :class:`app.calcom.CalComClient` so the exact
same tools/dispatch run against it unchanged. Seeded with a couple of bookings so a
reviewer can list / book / cancel / reschedule without any cal.com (or LLM) keys.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from zoneinfo import ZoneInfo

from .calcom import CalComError, EventType

_TZ = "America/New_York"


def _default_clock() -> datetime:
    return datetime.now(timezone.utc)


class MockCalClient:
    def __init__(self, clock: Callable[[], datetime] | None = None) -> None:
        self._clock = clock or _default_clock
        self._tz = ZoneInfo(_TZ)
        self._event_types = [
            EventType(id=1, title="30 min meeting", slug="30min", length_minutes=30, hidden=False),
            EventType(id=2, title="15 min meeting", slug="15min", length_minutes=15, hidden=False),
        ]
        self._bookings: list[dict[str, Any]] = []
        self._seq = 0
        self._seed()

    async def aclose(self) -> None:  # parity with the real client
        return None

    # ── seed data ────────────────────────────────────────────────────────────
    def _now_local(self) -> datetime:
        return self._clock().astimezone(self._tz)

    def _seed(self) -> None:
        now = self._now_local()
        # A "3pm" booking — today if 3pm hasn't passed, otherwise tomorrow — so
        # "cancel/move my 3pm" always has a target regardless of wall-clock time.
        three = now.replace(hour=15, minute=0, second=0, microsecond=0)
        if three <= now:
            three += timedelta(days=1)
        self._make(three, 30, "Jordan Patel", "jordan@example.com")
        # A meeting tomorrow morning.
        tmrw_10 = (now + timedelta(days=1)).replace(hour=10, minute=0, second=0, microsecond=0)
        self._make(tmrw_10, 15, "Priya Shah", "priya@example.com")

    def _make(self, start_local: datetime, minutes: int, name: str, email: str) -> dict[str, Any]:
        self._seq += 1
        uid = f"mock{self._seq:03d}"
        end_local = start_local + timedelta(minutes=minutes)
        booking = {
            "uid": uid,
            "title": f"{minutes} min meeting between Review User and {name}",
            "status": "accepted",
            "start": start_local.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
            "end": end_local.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
            "duration": minutes,
            "attendees": [{"name": name, "email": email, "timeZone": _TZ}],
            "meetingUrl": f"https://mock.cal.local/{uid}",
        }
        self._bookings.append(booking)
        return booking

    # ── client surface ───────────────────────────────────────────────────────
    async def get_me(self) -> dict[str, Any]:
        return {"name": "Review User", "email": "review@example.com", "timeZone": _TZ, "username": "review"}

    async def list_event_types(self) -> list[EventType]:
        return list(self._event_types)

    async def get_slots(
        self,
        event_type_id: int,
        start: str,
        end: str,
        time_zone: str,
        *,
        booking_uid_to_reschedule: str | None = None,
    ) -> dict[str, list[dict[str, str]]]:
        tz = ZoneInfo(time_zone)
        sd = datetime.fromisoformat(start.replace("Z", "+00:00")).astimezone(tz).date()
        ed = datetime.fromisoformat(end.replace("Z", "+00:00")).astimezone(tz).date()  # exclusive
        now = self._clock().astimezone(tz)
        # When rescheduling, the booking's own slot shouldn't count as busy.
        taken = self._busy_local(tz, exclude_uid=booking_uid_to_reschedule)

        out: dict[str, list[dict[str, str]]] = {}
        day = sd
        while day < ed:
            slots = []
            for minutes_from_9 in range(0, (16 - 9) * 60 + 31, 30):  # 9:00 … 16:30
                t = datetime.combine(day, datetime.min.time(), tzinfo=tz) + timedelta(hours=9, minutes=minutes_from_9)
                if t <= now or (t.date(), t.hour, t.minute) in taken:
                    continue
                slots.append({"start": t.isoformat()})
            if slots:
                out[day.isoformat()] = slots
            day += timedelta(days=1)
        return out

    async def list_bookings(
        self,
        *,
        status: list[str] | None = None,
        after_start: str | None = None,
        before_end: str | None = None,
        attendee_name: str | None = None,
        attendee_email: str | None = None,
        event_type_id: int | None = None,
        sort_start: str = "asc",
        limit: int = 50,
        cursor: str | None = None,
        max_pages: int = 20,
    ) -> list[dict[str, Any]]:
        now = self._clock()
        wanted = status[0] if status else "all"
        after = datetime.fromisoformat(after_start.replace("Z", "+00:00")) if after_start else None
        before = datetime.fromisoformat(before_end.replace("Z", "+00:00")) if before_end else None
        result = []
        for b in self._bookings:
            start = datetime.fromisoformat(b["start"].replace("Z", "+00:00"))
            if wanted == "upcoming" and not (b["status"] == "accepted" and start >= now):
                continue
            if wanted == "past" and not start < now:
                continue
            if wanted == "cancelled" and b["status"] != "cancelled":
                continue
            if after and start < after:
                continue
            if before and start > before:
                continue
            if attendee_name and not any(attendee_name.lower() in (a.get("name") or "").lower() for a in b["attendees"]):
                continue
            if attendee_email and not any(attendee_email.lower() == (a.get("email") or "").lower() for a in b["attendees"]):
                continue
            result.append(dict(b))
        result.sort(key=lambda x: x["start"], reverse=(sort_start == "desc"))
        return result[:limit]

    async def create_booking(
        self,
        *,
        event_type_id: int,
        start: str,
        attendee_name: str,
        attendee_email: str,
        attendee_time_zone: str,
        notes: str | None = None,
        guests: list[str] | None = None,
    ) -> dict[str, Any]:
        minutes = next((e.length_minutes for e in self._event_types if e.id == event_type_id), 30)
        start_local = datetime.fromisoformat(start)
        return self._make(start_local, minutes, attendee_name, attendee_email)

    async def cancel_booking(self, uid: str, reason: str | None = None) -> dict[str, Any]:
        b = self._find(uid)
        b["status"] = "cancelled"
        return dict(b)

    async def reschedule_booking(self, uid: str, start: str, reason: str | None = None) -> dict[str, Any]:
        b = self._find(uid)
        minutes = b["duration"]
        start_local = datetime.fromisoformat(start)
        b["start"] = start_local.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        b["end"] = (start_local + timedelta(minutes=minutes)).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        # Real cal.com issues a new uid on reschedule; mimic that.
        self._seq += 1
        b["uid"] = f"mock{self._seq:03d}"
        return dict(b)

    # ── helpers ──────────────────────────────────────────────────────────────
    def _find(self, uid: str) -> dict[str, Any]:
        for b in self._bookings:
            if b["uid"] == uid:
                return b
        raise CalComError(f"Booking with uid={uid} not found")

    def _busy_local(self, tz: ZoneInfo, exclude_uid: str | None = None) -> set[tuple[Any, int, int]]:
        busy = set()
        for b in self._bookings:
            if b["status"] != "accepted" or b["uid"] == exclude_uid:
                continue
            local = datetime.fromisoformat(b["start"].replace("Z", "+00:00")).astimezone(tz)
            busy.add((local.date(), local.hour, local.minute))
        return busy
