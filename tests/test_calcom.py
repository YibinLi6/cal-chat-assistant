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
    assert captured["version"] == "2026-02-25"  # booking-write endpoint version
    assert captured["auth"] == "Bearer KEY"
    assert captured["body"]["eventTypeId"] == 42
    # start is normalised to UTC ending in Z (13:00-04:00 → 17:00Z)
    assert captured["body"]["start"] == "2026-06-18T17:00:00Z"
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
    assert captured["version"] == "2024-09-04"  # slots endpoint version (unchanged)
    assert captured["params"]["eventTypeId"] == "1"
    assert captured["params"]["timeZone"] == "America/New_York"
    # start/end normalised to UTC ending in Z
    assert captured["params"]["start"] == "2026-06-18T04:00:00Z"
    assert captured["params"]["end"] == "2026-06-19T04:00:00Z"


def test_slots_passes_booking_uid_to_reschedule():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["params"] = dict(request.url.params)
        return httpx.Response(200, json={"status": "success", "data": {}})

    async def go():
        client = CalComClient("KEY", transport=httpx.MockTransport(handler))
        await client.get_slots(
            1, "2026-06-18T00:00:00Z", "2026-06-19T00:00:00Z", "America/New_York",
            booking_uid_to_reschedule="abc123",
        )
        await client.aclose()

    _run(go())
    assert captured["params"]["bookingUidToReschedule"] == "abc123"


def test_cancel_and_reschedule_use_write_version():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen[str(request.url).rsplit("/", 1)[-1]] = {
            "version": request.headers.get("cal-api-version"),
            "body": json.loads(request.content) if request.content else {},
        }
        return httpx.Response(200, json={"status": "success", "data": {"uid": "x"}})

    async def go():
        client = CalComClient("KEY", transport=httpx.MockTransport(handler))
        await client.cancel_booking("u1", "no longer needed")
        await client.reschedule_booking("u1", "2026-06-18T13:00:00-04:00")
        await client.aclose()

    _run(go())
    assert seen["cancel"]["version"] == "2026-02-25"
    assert seen["reschedule"]["version"] == "2026-02-25"
    # reschedule start normalised to UTC Z
    assert seen["reschedule"]["body"]["start"] == "2026-06-18T17:00:00Z"


def test_list_bookings_follows_cursor_pagination_with_filters():
    pages = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        pages.append(params)
        assert request.headers.get("cal-api-version") == "2026-05-01"  # bookings-list version
        # Cal.com v2: response carries pagination.hasMore + pagination.nextCursor;
        # the next page passes that nextCursor back as `cursor`.
        if "cursor" not in params:
            return httpx.Response(200, json={
                "status": "success",
                "data": [{"uid": "a"}, {"uid": "b"}],
                "pagination": {"hasMore": True, "nextCursor": "cur2"},
            })
        return httpx.Response(200, json={
            "status": "success",
            "data": [{"uid": "c"}],
            "pagination": {"hasMore": False, "nextCursor": None},
        })

    async def go():
        client = CalComClient("KEY", transport=httpx.MockTransport(handler))
        out = await client.list_bookings(
            status=["upcoming"], after_start="2026-06-18T00:00:00-04:00",
            attendee_email="ada@example.com", event_type_id=42, limit=2,
        )
        await client.aclose()
        return out

    out = _run(go())
    assert [b["uid"] for b in out] == ["a", "b", "c"]  # both pages collected
    assert pages[0]["limit"] == "2"  # uses `limit`, not `take`
    assert "skip" not in pages[0]
    assert pages[0]["afterStart"] == "2026-06-18T04:00:00Z"  # filter normalised to Z
    assert pages[0]["attendeeEmail"] == "ada@example.com"
    assert pages[0]["eventTypeId"] == "42"
    assert pages[1]["cursor"] == "cur2"  # nextCursor passed back


def test_list_bookings_respects_max_pages():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(200, json={
            "status": "success",
            "data": [{"uid": f"u{calls['n']}"}],  # distinct each page
            "pagination": {"hasMore": True, "nextCursor": f"cur{calls['n']}"},  # never stops on its own
        })

    async def go():
        client = CalComClient("KEY", transport=httpx.MockTransport(handler))
        out = await client.list_bookings(max_pages=3)
        await client.aclose()
        return out

    out = _run(go())
    assert calls["n"] == 3  # capped, no infinite loop
    assert len(out) == 3


def test_list_bookings_dedupes_repeated_uid_across_pages():
    # Cursoring on a non-unique sort key can repeat a row at the page boundary.
    def handler(request: httpx.Request) -> httpx.Response:
        if "cursor" not in dict(request.url.params):
            return httpx.Response(200, json={"status": "success",
                "data": [{"uid": "a"}, {"uid": "b"}],
                "pagination": {"hasMore": True, "nextCursor": "c2"}})
        return httpx.Response(200, json={"status": "success",
            "data": [{"uid": "b"}, {"uid": "c"}],  # 'b' repeated from the previous page
            "pagination": {"hasMore": False, "nextCursor": None}})

    async def go():
        client = CalComClient("KEY", transport=httpx.MockTransport(handler))
        out = await client.list_bookings(limit=2)
        await client.aclose()
        return out

    out = _run(go())
    assert [b["uid"] for b in out] == ["a", "b", "c"]  # 'b' not duplicated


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
