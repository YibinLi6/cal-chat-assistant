"""Thin async wrapper around the cal.com v2 REST API.

Only the surface the assistant needs is implemented: profile + event types
(for context), slot lookup, and booking create / list / cancel / reschedule.

Each v2 endpoint pins its own ``cal-api-version`` date — these are verified
against the live API and centralised here so the rest of the app never has to
think about them.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import httpx

# Per-endpoint API versions (cal.com versions its v2 endpoints independently).
V_PROFILE = "2024-06-14"
V_EVENT_TYPES = "2024-06-14"
V_SLOTS = "2024-09-04"
V_BOOKINGS_LIST = "2026-05-01"   # GET /bookings
V_BOOKINGS_WRITE = "2026-02-25"  # POST create / cancel / reschedule

# Safety cap when following booking pagination so a runaway cursor can't loop forever.
MAX_BOOKING_PAGES = 20


def _utc_z(value: str) -> str:
    """Normalise an ISO-8601 datetime (with offset or trailing 'Z') to UTC ending in 'Z'.

    cal.com expects request timestamps in UTC; we keep friendly local strings only for
    the UI/model and convert at the wire boundary here.
    """
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


class CalComError(Exception):
    """Raised when the cal.com API returns an error; carries a human-readable message."""


@dataclass(slots=True)
class EventType:
    id: int
    title: str
    slug: str
    length_minutes: int
    hidden: bool


class CalComClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.cal.com/v2",
        *,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(30.0),
            transport=transport,  # injectable for tests
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "CalComClient":
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    # ── low-level request helpers ───────────────────────────────────────────
    async def _request_raw(self, method: str, path: str, version: str, **kwargs: Any) -> dict[str, Any]:
        """Send a request and return the full cal.com envelope (raising on error)."""
        headers = {"cal-api-version": version}
        try:
            resp = await self._client.request(method, path, headers=headers, **kwargs)
        except httpx.HTTPError as exc:  # network / timeout
            raise CalComError(f"Could not reach cal.com: {exc}") from exc

        # cal.com wraps both success and error in a JSON envelope.
        try:
            payload = resp.json()
        except ValueError:
            payload = {}

        if resp.status_code >= 400 or payload.get("status") == "error":
            raise CalComError(_extract_error(payload, resp.status_code))
        return payload

    async def _request(self, method: str, path: str, version: str, **kwargs: Any) -> Any:
        payload = await self._request_raw(method, path, version, **kwargs)
        return payload.get("data", payload)

    # ── endpoints ───────────────────────────────────────────────────────────
    async def get_me(self) -> dict[str, Any]:
        return await self._request("GET", "/me", V_PROFILE)

    async def list_event_types(self) -> list[EventType]:
        data = await self._request("GET", "/event-types", V_EVENT_TYPES)
        return [
            EventType(
                id=et["id"],
                title=et["title"],
                slug=et.get("slug", ""),
                length_minutes=et.get("lengthInMinutes", 0),
                hidden=et.get("hidden", False),
            )
            for et in data
        ]

    async def get_slots(
        self,
        event_type_id: int,
        start: str,
        end: str,
        time_zone: str,
        *,
        booking_uid_to_reschedule: str | None = None,
    ) -> dict[str, list[dict[str, str]]]:
        """Return available slots grouped by local date: ``{ "2026-06-15": [{start}], ... }``.

        ``start``/``end`` are normalised to UTC ``Z`` for the query. ``timeZone`` still
        controls the local dates the response is grouped by. When finding a new time for
        a booking being rescheduled, pass ``booking_uid_to_reschedule`` so that booking's
        own slot is treated as free rather than busy.
        """
        params: dict[str, Any] = {
            "eventTypeId": event_type_id,
            "start": _utc_z(start),
            "end": _utc_z(end),
            "timeZone": time_zone,
        }
        if booking_uid_to_reschedule:
            params["bookingUidToReschedule"] = booking_uid_to_reschedule
        return await self._request("GET", "/slots", V_SLOTS, params=params)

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
        max_pages: int = MAX_BOOKING_PAGES,
    ) -> list[dict[str, Any]]:
        """List bookings, mirroring the cal.com v2 ``GET /bookings`` filters.

        Pagination follows the documented cursor protocol: each response carries
        ``pagination.hasMore`` and ``pagination.nextCursor``; the next page passes that
        ``nextCursor`` back as ``cursor``. Capped at ``max_pages`` so a misbehaving
        cursor can't loop forever. ``after_start``/``before_end`` are normalised to UTC
        ``Z`` before being sent.
        """
        base: dict[str, Any] = {"limit": limit, "sortStart": sort_start}
        if status:
            base["status"] = status
        if after_start:
            base["afterStart"] = _utc_z(after_start)
        if before_end:
            base["beforeEnd"] = _utc_z(before_end)
        if attendee_name:
            base["attendeeName"] = attendee_name
        if attendee_email:
            base["attendeeEmail"] = attendee_email
        if event_type_id is not None:
            base["eventTypeId"] = event_type_id

        collected: list[dict[str, Any]] = []
        seen: set[str] = set()
        next_cursor = cursor
        for _ in range(max(1, max_pages)):
            params = dict(base)
            if next_cursor:
                params["cursor"] = next_cursor
            payload = await self._request_raw("GET", "/bookings", V_BOOKINGS_LIST, params=params)
            page = payload.get("data", payload)
            if isinstance(page, dict):  # tolerate a {"bookings": [...]} shape
                page = page.get("bookings", [])
            if not isinstance(page, list):
                break
            for b in page:
                # Cursoring on a non-unique sort key (e.g. several bookings sharing the same
                # start) can repeat a row across the page boundary — de-dupe by uid.
                uid = b.get("uid") if isinstance(b, dict) else None
                if uid is not None:
                    if uid in seen:
                        continue
                    seen.add(uid)
                collected.append(b)
            pagination = payload.get("pagination") or {}
            next_cursor = pagination.get("nextCursor")
            if not pagination.get("hasMore") or not next_cursor or not page:
                break
        return collected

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
        body: dict[str, Any] = {
            "start": _utc_z(start),
            "eventTypeId": event_type_id,
            "attendee": {
                "name": attendee_name,
                "email": attendee_email,
                "timeZone": attendee_time_zone,
                "language": "en",
            },
        }
        if notes:
            body["bookingFieldsResponses"] = {"notes": notes}
        if guests:
            body["guests"] = guests
        return await self._request("POST", "/bookings", V_BOOKINGS_WRITE, json=body)

    async def cancel_booking(self, uid: str, reason: str | None = None) -> dict[str, Any]:
        body = {"cancellationReason": reason} if reason else {}
        return await self._request("POST", f"/bookings/{uid}/cancel", V_BOOKINGS_WRITE, json=body)

    async def reschedule_booking(
        self, uid: str, start: str, reason: str | None = None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"start": _utc_z(start)}
        if reason:
            body["reschedulingReason"] = reason
        return await self._request("POST", f"/bookings/{uid}/reschedule", V_BOOKINGS_WRITE, json=body)


def _extract_error(payload: dict[str, Any], status_code: int) -> str:
    """Pull the most useful message out of a cal.com error envelope."""
    err = payload.get("error")
    if isinstance(err, dict):
        msg = err.get("message")
        if isinstance(msg, dict):  # occasionally nested
            msg = msg.get("message")
        if msg:
            return str(msg)
    if isinstance(err, str):
        return err
    return f"cal.com returned HTTP {status_code}"
