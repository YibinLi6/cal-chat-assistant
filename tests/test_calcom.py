"""Tests for the cal.com client: request shaping, version headers, error parsing."""
from __future__ import annotations

import asyncio
import json

import httpx

from app.calcom import CalComClient, CalComError, _extract_error


def _run(coro):
    return asyncio.run(coro)


def test_create_booking_shapes_request_and_sets_version():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["version"] = request.headers.get("cal-api-version")
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json={"status": "success", "data": {"uid": "abc", "title": "x"}})

    async def go():
        client = CalComClient("KEY", transport=httpx.MockTransport(handler))
        data = await client.create_booking(
            event_type_id=42,
            start="2026-06-18T13:00:00-04:00",
            attendee_name="Ada",
            attendee_email="ada@example.com",
            attendee_time_zone="America/New_York",
            notes="intro",
        )
        await client.aclose()
        return data

    data = _run(go())
    assert data == {"uid": "abc", "title": "x"}
    assert captured["method"] == "POST"
    assert captured["url"].endswith("/bookings")
    assert captured["version"] == "2024-08-13"  # bookings endpoint version
    assert captured["auth"] == "Bearer KEY"
    assert captured["body"]["eventTypeId"] == 42
    assert captured["body"]["attendee"]["email"] == "ada@example.com"
    assert captured["body"]["bookingFieldsResponses"]["notes"] == "intro"


def test_slots_uses_correct_version_and_params():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["version"] = request.headers.get("cal-api-version")
        captured["params"] = dict(request.url.params)
        return httpx.Response(200, json={"status": "success", "data": {"2026-06-18": []}})

    async def go():
        client = CalComClient("KEY", transport=httpx.MockTransport(handler))
        out = await client.get_slots(1, "2026-06-18T00:00:00-04:00", "2026-06-19T00:00:00-04:00", "America/New_York")
        await client.aclose()
        return out

    out = _run(go())
    assert out == {"2026-06-18": []}
    assert captured["version"] == "2024-09-04"  # slots endpoint version
    assert captured["params"]["eventTypeId"] == "1"
    assert captured["params"]["timeZone"] == "America/New_York"


def test_api_error_envelope_raises_calcomerror():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={"status": "error", "error": {"message": "Booking with uid=zzz not found"}},
        )

    async def go():
        client = CalComClient("KEY", transport=httpx.MockTransport(handler))
        try:
            await client.cancel_booking("zzz")
        finally:
            await client.aclose()

    try:
        _run(go())
        assert False, "expected CalComError"
    except CalComError as exc:
        assert "uid=zzz not found" in str(exc)


def test_extract_error_variants():
    assert _extract_error({"error": {"message": "boom"}}, 400) == "boom"
    assert _extract_error({"error": {"message": {"message": "nested"}}}, 400) == "nested"
    assert _extract_error({"error": "plain"}, 400) == "plain"
    assert _extract_error({}, 503) == "cal.com returned HTTP 503"
