"""Tests for tool dispatch + the localisation/formatting helpers."""
from __future__ import annotations

import asyncio
from zoneinfo import ZoneInfo

from app.calcom import CalComError, EventType
from app.tools import SessionContext, _booking_summary, _datetime_label, _time_label, dispatch


def _run(coro):
    return asyncio.run(coro)


def _ctx():
    return SessionContext(
        time_zone="America/New_York",
        user_name="DereK",
        user_email="derek@example.com",
        event_types=[EventType(id=30, title="30 min meeting", slug="30min", length_minutes=30, hidden=False)],
    )


class FakeCal:
    """Stand-in for CalComClient capturing calls and returning canned data."""

    def __init__(self):
        self.calls = []

    async def get_slots(self, event_type_id, start, end, time_zone):
        self.calls.append(("get_slots", event_type_id, start, end, time_zone))
        return {
            "2026-06-18": [
                {"start": "2026-06-18T09:00:00.000-04:00"},
                {"start": "2026-06-18T14:30:00.000-04:00"},
            ],
            "2026-06-19": [],
        }

    async def list_bookings(self, status=None, take=50, sort_start="asc"):
        self.calls.append(("list_bookings", status))
        return [
            {
                "uid": "bk1",
                "title": "30 min meeting between DereK and Ada",
                "status": "accepted",
                "start": "2026-06-18T18:30:00.000Z",
                "duration": 30,
                "attendees": [{"name": "Ada", "email": "ada@example.com"}],
                "meetingUrl": "https://cal.com/video/bk1",
            }
        ]

    async def create_booking(self, **kwargs):
        self.calls.append(("create_booking", kwargs))
        return {
            "uid": "new1",
            "title": "30 min meeting between DereK and Ada",
            "status": "accepted",
            "start": "2026-06-18T18:30:00.000Z",
            "duration": 30,
            "attendees": [{"name": "Ada", "email": "ada@example.com"}],
            "meetingUrl": "https://cal.com/video/new1",
        }

    async def cancel_booking(self, uid, reason=None):
        self.calls.append(("cancel_booking", uid, reason))
        return {"uid": uid, "status": "cancelled"}


def test_time_and_datetime_labels_localise():
    tz = ZoneInfo("America/New_York")
    # 18:30 UTC == 2:30 PM EDT
    assert _time_label("2026-06-18T18:30:00.000Z", tz) == "2:30 PM"
    assert _datetime_label("2026-06-18T18:30:00.000Z", tz) == "Thu, Jun 18, 2026 at 2:30 PM EDT"


def test_find_available_slots_groups_and_labels():
    out = _run(dispatch("find_available_slots", {"event_type_id": 30, "date_from": "2026-06-18", "date_to": "2026-06-19"}, client=FakeCal(), ctx=_ctx()))
    assert out["event_type"] == "30 min meeting"
    assert out["duration_minutes"] == 30
    assert out["total_slots"] == 2
    # empty day dropped
    assert [d["date"] for d in out["days"]] == ["2026-06-18"]
    day = out["days"][0]
    assert day["weekday"] == "Thursday"
    assert day["slots"][0]["label"] == "9:00 AM"
    assert day["slots"][1]["label"] == "2:30 PM"
    # exact start preserved for booking
    assert day["slots"][1]["start"] == "2026-06-18T14:30:00.000-04:00"


def test_list_bookings_summarises():
    out = _run(dispatch("list_bookings", {}, client=FakeCal(), ctx=_ctx()))
    assert out["count"] == 1
    b = out["bookings"][0]
    assert b["uid"] == "bk1"
    assert b["when"] == "Thu, Jun 18, 2026 at 2:30 PM EDT"
    assert b["attendees"] == [{"name": "Ada", "email": "ada@example.com"}]
    assert b["meeting_url"] == "https://cal.com/video/bk1"


def test_create_booking_marks_booked_and_passes_timezone():
    fake = FakeCal()
    out = _run(dispatch("create_booking", {
        "event_type_id": 30,
        "start": "2026-06-18T14:30:00.000-04:00",
        "attendee_name": "Ada",
        "attendee_email": "ada@example.com",
    }, client=fake, ctx=_ctx()))
    assert out["booked"] is True
    assert out["uid"] == "new1"
    # tool injected the owner's timezone, not the model
    _, kwargs = fake.calls[0]
    assert kwargs["attendee_time_zone"] == "America/New_York"


def test_dispatch_wraps_calcom_errors():
    class Boom(FakeCal):
        async def cancel_booking(self, uid, reason=None):
            raise CalComError("Booking not found")

    out = _run(dispatch("cancel_booking", {"booking_uid": "zzz"}, client=Boom(), ctx=_ctx()))
    assert out == {"error": "Booking not found"}


def test_dispatch_unknown_tool():
    out = _run(dispatch("nope", {}, client=FakeCal(), ctx=_ctx()))
    assert "Unknown tool" in out["error"]
