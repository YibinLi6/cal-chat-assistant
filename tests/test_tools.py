"""Tests for tool dispatch + the localisation/formatting helpers."""
from __future__ import annotations

import asyncio
from zoneinfo import ZoneInfo

from app.calcom import CalComError, EventType
from app.tools import ConfirmationStore, SessionContext, _booking_summary, _datetime_label, _time_label, dispatch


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

    async def get_slots(self, event_type_id, start, end, time_zone, *, booking_uid_to_reschedule=None):
        self.calls.append(("get_slots", event_type_id, start, end, time_zone, booking_uid_to_reschedule))
        return {
            "2026-06-18": [
                {"start": "2026-06-18T09:00:00.000-04:00"},
                {"start": "2026-06-18T14:30:00.000-04:00"},
            ],
            "2026-06-19": [],
        }

    async def list_bookings(self, *, status=None, after_start=None, before_end=None,
                            attendee_name=None, attendee_email=None, event_type_id=None,
                            sort_start="asc", limit=50, cursor=None, max_pages=20):
        self.calls.append(("list_bookings", {
            "status": status, "after_start": after_start, "before_end": before_end,
            "attendee_name": attendee_name, "attendee_email": attendee_email,
            "event_type_id": event_type_id,
        }))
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

    async def reschedule_booking(self, uid, start, reason=None):
        self.calls.append(("reschedule_booking", uid, start, reason))
        return {"uid": "resched1", "status": "accepted", "start": start, "attendees": []}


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

    # No confirmations store (review/direct path) → runs straight through to the call.
    out = _run(dispatch("cancel_booking", {"booking_uid": "zzz"}, client=Boom(), ctx=_ctx()))
    assert out == {"error": "Booking not found"}


def test_dispatch_unknown_tool():
    out = _run(dispatch("nope", {}, client=FakeCal(), ctx=_ctx()))
    assert "Unknown tool" in out["error"]


# ── server-side, two-step confirmation (real token, not a model-set flag) ─────
def test_cancel_needs_token_from_a_prior_turn():
    fake = FakeCal()
    store = ConfirmationStore()
    store.begin_turn()  # turn 1
    # First call: no change; the server issues a token.
    out1 = _run(dispatch("cancel_booking", {"booking_uid": "bk1"}, client=fake, ctx=_ctx(), confirmations=store))
    assert out1.get("needs_confirmation") is True
    assert out1["booking_uid"] == "bk1"
    token = out1["confirmation_token"]
    assert token and not fake.calls  # nothing cancelled yet

    # Same-turn retry with the token is STILL refused — can't self-confirm in one turn.
    out_same = _run(dispatch("cancel_booking", {"booking_uid": "bk1", "confirmation_token": token}, client=fake, ctx=_ctx(), confirmations=store))
    assert out_same.get("needs_confirmation") is True
    assert not fake.calls

    # Next turn: the token issued in turn 1 becomes consumable → the action runs.
    store.begin_turn()  # turn 2
    out2 = _run(dispatch("cancel_booking", {"booking_uid": "bk1", "confirmation_token": token}, client=fake, ctx=_ctx(), confirmations=store))
    assert out2["cancelled"] is True
    assert fake.calls[0][0] == "cancel_booking"


def test_confirmation_token_is_bound_to_the_exact_action():
    fake = FakeCal()
    store = ConfirmationStore()
    store.begin_turn()
    token = _run(dispatch("cancel_booking", {"booking_uid": "bk1"}, client=fake, ctx=_ctx(), confirmations=store))["confirmation_token"]
    store.begin_turn()
    # Reusing bk1's token to cancel a different booking is rejected (re-issues, no-op).
    out = _run(dispatch("cancel_booking", {"booking_uid": "bk2", "confirmation_token": token}, client=fake, ctx=_ctx(), confirmations=store))
    assert out.get("needs_confirmation") is True
    assert not fake.calls


def test_create_and_reschedule_are_also_gated():
    for name, args in (
        ("create_booking", {"event_type_id": 30, "start": "2026-06-18T14:30:00.000-04:00", "attendee_name": "Ada", "attendee_email": "ada@example.com"}),
        ("reschedule_booking", {"booking_uid": "bk1", "new_start": "2026-06-18T14:30:00.000-04:00"}),
    ):
        fake = FakeCal()
        store = ConfirmationStore()
        store.begin_turn()
        out1 = _run(dispatch(name, dict(args), client=fake, ctx=_ctx(), confirmations=store))
        assert out1.get("needs_confirmation") is True
        assert not fake.calls  # no mutation on the first call
        store.begin_turn()
        out2 = _run(dispatch(name, {**args, "confirmation_token": out1["confirmation_token"]}, client=fake, ctx=_ctx(), confirmations=store))
        assert out2.get("booked") or out2.get("rescheduled")


def test_no_confirmations_store_runs_directly():
    # The review/mock path passes no store and is not gated.
    fake = FakeCal()
    out = _run(dispatch("cancel_booking", {"booking_uid": "bk1"}, client=fake, ctx=_ctx()))
    assert out["cancelled"] is True


def test_find_slots_forwards_reschedule_uid():
    fake = FakeCal()
    _run(dispatch("find_available_slots", {
        "event_type_id": 30, "date_from": "2026-06-18", "date_to": "2026-06-18",
        "booking_uid_to_reschedule": "bk1",
    }, client=fake, ctx=_ctx()))
    # the booking uid is forwarded to the slots lookup so its own slot reads as free
    assert fake.calls[0][0] == "get_slots"
    assert fake.calls[0][5] == "bk1"


def test_list_bookings_forwards_filters_to_client():
    fake = FakeCal()
    _run(dispatch("list_bookings", {
        "filter": "all", "after_start": "2026-06-18T09:30:00-04:00",
        "attendee_email": "ada@example.com", "event_type_id": 30,
    }, client=fake, ctx=_ctx()))
    _, kwargs = fake.calls[0]
    assert kwargs["status"] is None  # "all" → no status filter
    assert kwargs["after_start"] == "2026-06-18T09:30:00-04:00"  # full datetime passes through
    assert kwargs["attendee_email"] == "ada@example.com"
    assert kwargs["event_type_id"] == 30


def test_list_bookings_date_only_bounds_use_owner_timezone():
    # _ctx() is America/New_York (EDT, -04:00 in June). A bare date must anchor to the
    # local day, not UTC midnight (which would land on the wrong day for NY).
    fake = FakeCal()
    _run(dispatch("list_bookings", {
        "filter": "all", "after_start": "2026-06-18", "before_end": "2026-06-18",
    }, client=fake, ctx=_ctx()))
    _, kwargs = fake.calls[0]
    assert kwargs["after_start"] == "2026-06-18T00:00:00-04:00"   # start of the local day
    assert kwargs["before_end"] == "2026-06-19T00:00:00-04:00"    # next local midnight (exclusive)


# ── confirmation token: bound to the full payload, survives clarifications ────
def test_create_token_is_bound_to_name_notes_and_guests():
    base = {"event_type_id": 30, "start": "2026-06-18T14:30:00.000-04:00",
            "attendee_name": "Ada", "attendee_email": "ada@example.com"}
    for changed in ({"attendee_name": "Bob"}, {"notes": "different"}, {"guests": ["x@e.com"]}):
        fake = FakeCal()
        store = ConfirmationStore()
        store.begin_turn()
        token = _run(dispatch("create_booking", dict(base), client=fake, ctx=_ctx(), confirmations=store))["confirmation_token"]
        store.begin_turn()
        # same slot + email, but a field that changes the invite differs → token is void
        out = _run(dispatch("create_booking", {**base, **changed, "confirmation_token": token}, client=fake, ctx=_ctx(), confirmations=store))
        assert out.get("needs_confirmation") is True
        assert not fake.calls


def test_cancel_token_is_bound_to_reason():
    fake = FakeCal()
    store = ConfirmationStore()
    store.begin_turn()
    token = _run(dispatch("cancel_booking", {"booking_uid": "bk1", "reason": "dup"}, client=fake, ctx=_ctx(), confirmations=store))["confirmation_token"]
    store.begin_turn()
    out = _run(dispatch("cancel_booking", {"booking_uid": "bk1", "reason": "changed", "confirmation_token": token}, client=fake, ctx=_ctx(), confirmations=store))
    assert out.get("needs_confirmation") is True
    assert not fake.calls


def test_confirmation_token_accepts_equivalent_values():
    # The confirm call differs only in trivially-equivalent ways (email case, trailing
    # space, Z vs offset, "30" vs 30) — it should still consume the token, not re-ask.
    fake = FakeCal()
    store = ConfirmationStore()
    store.begin_turn()
    issue_args = {"event_type_id": 30, "start": "2026-06-18T14:30:00.000-04:00",
                  "attendee_name": "Ada Lovelace ", "attendee_email": "Ada@Example.com"}
    token = _run(dispatch("create_booking", dict(issue_args), client=fake, ctx=_ctx(), confirmations=store))["confirmation_token"]
    store.begin_turn()
    confirm_args = {"event_type_id": "30", "start": "2026-06-18T18:30:00Z",
                    "attendee_name": "Ada Lovelace", "attendee_email": "ada@example.com",
                    "confirmation_token": token}
    out = _run(dispatch("create_booking", confirm_args, client=fake, ctx=_ctx(), confirmations=store))
    assert out.get("booked") is True


def test_confirmation_token_survives_an_intervening_clarification_turn():
    fake = FakeCal()
    store = ConfirmationStore()
    store.begin_turn()  # turn 1: assistant proposes the cancel, server issues a token
    token = _run(dispatch("cancel_booking", {"booking_uid": "bk1"}, client=fake, ctx=_ctx(), confirmations=store))["confirmation_token"]
    store.begin_turn()  # turn 2: user asks "which one again?" — no confirmation yet
    store.begin_turn()  # turn 3: user finally says "yes"
    out = _run(dispatch("cancel_booking", {"booking_uid": "bk1", "confirmation_token": token}, client=fake, ctx=_ctx(), confirmations=store))
    assert out["cancelled"] is True  # original token still valid
