"""Thin async wrapper around the cal.com v2 REST API.

Only the surface the assistant needs is implemented: profile + event types
(for context), slot lookup, and booking create / list / cancel / reschedule.

Each v2 endpoint pins its own ``cal-api-version`` date — these are verified
against the live API and centralised here so the rest of the app never has to
think about them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

# Per-endpoint API versions (cal.com versions its v2 endpoints independently).
V_PROFILE = "2024-06-14"
V_EVENT_TYPES = "2024-06-14"
V_SLOTS = "2024-09-04"
V_BOOKINGS = "2024-08-13"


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

    # ── low-level request helper ────────────────────────────────────────────
    async def _request(self, method: str, path: str, version: str, **kwargs: Any) -> Any:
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
        self, event_type_id: int, start: str, end: str, time_zone: str
    ) -> dict[str, list[dict[str, str]]]:
        """Return available slots grouped by local date: ``{ "2026-06-15": [{start}], ... }``."""
        params = {
            "eventTypeId": event_type_id,
            "start": start,
            "end": end,
            "timeZone": time_zone,
        }
        return await self._request("GET", "/slots", V_SLOTS, params=params)

    async def list_bookings(
        self, status: list[str] | None = None, take: int = 50, sort_start: str = "asc"
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"take": take, "sortStart": sort_start}
        if status:
            params["status"] = status
        return await self._request("GET", "/bookings", V_BOOKINGS, params=params)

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
            "start": start,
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
        return await self._request("POST", "/bookings", V_BOOKINGS, json=body)

    async def cancel_booking(self, uid: str, reason: str | None = None) -> dict[str, Any]:
        body = {"cancellationReason": reason} if reason else {}
        return await self._request("POST", f"/bookings/{uid}/cancel", V_BOOKINGS, json=body)

    async def reschedule_booking(
        self, uid: str, start: str, reason: str | None = None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"start": start}
        if reason:
            body["reschedulingReason"] = reason
        return await self._request("POST", f"/bookings/{uid}/reschedule", V_BOOKINGS, json=body)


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
