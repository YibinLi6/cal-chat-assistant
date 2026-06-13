# Cal Assistant — a conversational scheduling assistant

A chatbot that lets a busy founder run their [cal.com](https://cal.com) calendar by
typing plain English — _"book a 30-min intro with a candidate Thursday afternoon"_,
_"what's on my calendar tomorrow?"_, _"move my 3pm to later today"_ — with no forms
and no menus.

It ships as both a **web chat UI** and a **terminal client**, backed by the same
engine: a **pluggable LLM provider** drives the conversation and decides when to call
a set of typed tools that wrap the **cal.com v2 REST API**. The provider can be
**Claude** (Anthropic), **any OpenAI-compatible API** (Google Gemini, OpenRouter,
Together, a local vLLM/Ollama server, or [Agnes AI](https://agnes-ai.com)), or
**none** — a no-LLM **review mode** that runs the whole thing on a mock calendar with
zero API keys.

> **Reviewers: start here.** `LLM_PROVIDER=none` + no cal.com key runs the four
> workflows end-to-end on in-memory mock data, no credentials required. See
> [Review mode](#review-mode-no-credentials-required).

---

## What it does

Through chat, the user can:

- **📅 Book** a new event — the assistant infers the event type, finds real open
  slots, collects the invitee's name/email, confirms, and creates the booking.
- **👀 See** their scheduled events — _"what's on this week?"_
- **❌ Cancel** an event — finds the right booking and cancels it after a confirm.
- **🔄 Reschedule** an event — moves it to another real open slot.

Everything is timezone-aware (the owner's cal.com timezone), and the assistant only
ever offers times the API actually returned — it never invents availability.

---

## How it works

```
┌─────────────┐     ┌──────────────────────────────────────┐     ┌──────────────┐
│  Web UI      │     │  Assistant — provider tool-use loop  │     │  cal.com v2  │
│  (chat) ─────┼────▶│  (Claude · OpenAI-compatible · none) │     │  REST API    │
│              │ NDJSON  system prompt: now, tz, event types │     │              │
│  CLI    ─────┼────▶│  ┌────────────────────────────────┐  │     │  /me         │
└─────────────┘     │  │ tools:                          │──┼────▶│  /event-types│
                     │  │  find_available_slots           │  │     │  /slots      │
                     │  │  list_bookings                  │  │     │  /bookings   │
                     │  │  create / cancel / reschedule   │  │◀────┤  …           │
                     │  └────────────────────────────────┘  │     └──────────────┘
                     └──────────────────────────────────────┘
```

A turn runs a streaming **agentic loop**: the model streams a reply; if it asks for a
tool, the tool runs against cal.com, the result is fed back, and the loop continues
until the model has a final answer. Both front-ends consume the same stream of events
(`text`, `tool_call`, `tool_result`, …), so the web UI and CLI behave identically.

### Why this design

- **Provider-pluggable, one tool layer.** The LLM is behind a small `LLMProvider`
  interface, so Claude and any OpenAI-compatible API are swappable via one env var.
  Both reuse the exact same tool schemas, dispatch, and event stream — the only
  per-provider code is the message format and the model call. The `none` provider is a
  first-class **review mode**: a rule-based interpreter that drives that *same* tool
  layer, so the four workflows work with zero credentials — and it doubles as the
  graceful fallback if an LLM key is missing or fails.
- **LLM as the conversational layer, tools as the hands.** Claude handles all the
  messy natural-language parts — intent, relative dates (_"next Tuesday"_, _"my
  3pm"_), clarifying questions, confirmations. The tools are small, typed, and
  side-effect-explicit, so the model can't touch the calendar except through them.
- **Tools return _localised, pre-digested_ JSON**, not raw API payloads. Slots come
  back with both the exact ISO `start` (for booking) and a friendly `"2:00 PM"`
  label, already in the owner's timezone. This keeps the model accurate and the
  token cost low.
- **The owner is always the host; the attendee is the other person.** When the
  founder books "an intro with a candidate", the assistant knows it needs the
  _candidate's_ name and email — that distinction is baked into the system prompt.
- **Confirm before mutating — a real server-side handshake.** Every calendar mutation
  (`create_booking`, `cancel_booking`, `reschedule_booking`) is gated in `dispatch` by a
  two-step **token** handshake, not a flag the model can fabricate: the first call makes
  no change and returns `needs_confirmation` + a server-issued token bound to that exact
  action (every field that changes the booking or the invite — name, email, notes, guests,
  reason — is part of the key). The model must relay the change and only call again with
  that token once the user agrees. A token can't be used in the turn it was issued (so it
  can't be auto-supplied inside one agent loop) but does survive an intervening
  clarification turn. The web UI also shows live "Checking availability… ✓" / "Booking the
  event… ✓" chips so the user can see what's happening.
- **Streaming everywhere** for a responsive feel; adaptive thinking is on so the
  model reasons carefully about date math and which event type to use.

---

## Review mode (no credentials required)

The fastest way to evaluate the project — **no LLM key, no cal.com key, nothing paid:**

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env          # ships with LLM_PROVIDER=none and a blank cal.com key
.venv/bin/python cli.py       # ...or: .venv/bin/python run.py  →  http://127.0.0.1:8000
```

With `LLM_PROVIDER=none` and no `CALCOM_API_KEY`, the app runs an **in-memory mock
calendar** (seeded with a couple of bookings) and a small **rule-based interpreter**
in place of an LLM. It reuses the exact same tools and dispatch layer as the real
providers, so all four required workflows work end-to-end on mock data:

```text
you › what's on my calendar tomorrow
      · list_bookings
cal › Here's what you have tomorrow:
      • Tue, Jun 16, 2026 at 10:00 AM EDT — 15 min meeting between Review User and Priya Shah (with Priya Shah)

you › book a 30-min intro with Sarah tomorrow afternoon
      · find_available_slots · create_booking
cal › Booked — 30 min meeting with Sarah on Tue, Jun 16, 2026 at 12:00 PM EDT (assuming tomorrow; used sarah@example.com).
      Meeting link: https://mock.cal.local/mock003

you › move my 3pm to later today
      · list_bookings · find_available_slots · reschedule_booking
cal › Moved your meeting from Mon, Jun 15, 2026 at 3:00 PM EDT to Mon, Jun 15, 2026 at 3:30 PM EDT.

you › cancel my 3pm meeting
      · list_bookings · cancel_booking
cal › Cancelled your Mon, Jun 15, 2026 at 3:00 PM EDT — 30 min meeting between Review User and Jordan Patel.
```

Review mode is rule-based, so it understands the four scheduling commands above (and
close variants), not free-form chat — for full natural conversation, plug in an LLM
provider below. Point it at your **real** cal.com by setting `CALCOM_API_KEY`.

## LLM providers

Pick the conversational engine with `LLM_PROVIDER` in `.env`:

| `LLM_PROVIDER`      | Uses                                   | Reads                                                                       |
| ------------------- | -------------------------------------- | --------------------------------------------------------------------------- |
| `none`              | No LLM — rule-based **review mode**    | — (works with the mock calendar; no keys)                                   |
| `anthropic`         | Claude via the Anthropic SDK           | `ANTHROPIC_API_KEY`, `CAL_MODEL`                                            |
| `openai_compatible` | Any OpenAI-compatible API              | `OPENAI_COMPATIBLE_API_KEY`, `OPENAI_COMPATIBLE_BASE_URL`, `OPENAI_COMPATIBLE_MODEL` |

The two LLM providers reuse the **same tool schemas and dispatch layer** — only the
message format and the model call differ (Anthropic content blocks vs. OpenAI function
calls).

**Graceful fallback.** If the selected provider is missing credentials, or fails at
runtime (e.g. an expired key returns `401`), the app **falls back to review mode**
with a clear explanation instead of crashing. Nothing is hard-required.

**OpenAI-compatible — Google Gemini** (recommended example; has a generous free tier):

```bash
LLM_PROVIDER=openai_compatible
OPENAI_COMPATIBLE_API_KEY=your_gemini_api_key          # https://aistudio.google.com/apikey
OPENAI_COMPATIBLE_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
OPENAI_COMPATIBLE_MODEL=gemini-2.5-flash
```

**OpenAI-compatible — Agnes AI** (optional; just one of many such providers):

```bash
LLM_PROVIDER=openai_compatible
OPENAI_COMPATIBLE_API_KEY=your_agnes_api_key
OPENAI_COMPATIBLE_BASE_URL=https://api.agnes-ai.com/api/v1
OPENAI_COMPATIBLE_MODEL=sapiens-ai/agnes-1.5-pro       # or sapiens-ai/agnes-1.5-lite
```

The same three variables also point at OpenRouter, Together, Groq, a local
vLLM/Ollama server, etc. — just change the base URL, key, and model. None of these
(Agnes included) are required; they're interchangeable options.

## Setup

Requires Python 3.10+.

```bash
# 1. install
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. configure
cp .env.example .env
# Out of the box this is review mode (no keys). To use a real LLM and/or your real
# cal.com, set LLM_PROVIDER + that provider's keys, and CALCOM_API_KEY.
```

- `CALCOM_API_KEY` — from cal.com → Settings → Developer → API keys. Blank ⇒ mock calendar.
- For `anthropic`: `ANTHROPIC_API_KEY` from the [Anthropic Console](https://console.anthropic.com/settings/keys).
- For `openai_compatible`: see the Gemini / Agnes examples above.

## Run

**Review mode (no keys):** see [above](#review-mode-no-credentials-required).

**Web UI:**

```bash
.venv/bin/python run.py
# open http://127.0.0.1:8000
```

**Terminal:**

```bash
.venv/bin/python cli.py
```

Example session:

```
you › book a 30 min intro with a candidate thursday afternoon
cal ›
  · checking availability… ✓
  Thursday, Jun 18 has afternoon openings: 1:00, 1:30, 2:00, 2:30, 3:00, 3:30, or 4:00 PM.
  What's the candidate's name and email, and which time works?

you › Ada Lovelace, ada@example.com — 2pm
cal ›
  Quick check: 30-min intro with Ada Lovelace (ada@example.com), Thu Jun 18 at 2:00 PM ET. Book it?

you › yes
cal ›
  · booking the event… ✓
  Done — booked for Thu, Jun 18 at 2:00 PM ET. Meeting link: https://app.cal.com/video/…
```

## Test

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The tests cover the cal.com client (request shaping, the per-endpoint API-version
headers, UTC-`Z` time normalisation, `bookingUidToReschedule`, booking-list filters,
**cursor** pagination with a page cap and `uid` de-duplication, error parsing), the
tool layer (slot grouping, timezone localisation, booking summaries, the **two-step
server-side confirmation token** for create/cancel/reschedule incl. its can't-self-confirm
and action-binding guarantees, the exposed list filters, error handling), the **provider
layer** (selection, no-key fallback, the OpenAI tool-call loop via a mocked client,
Anthropic + OpenAI runtime errors mapping to review-mode fallback while transient 429s
surface as errors, runtime fallback **without writing to the live calendar**, and review
mode forcing the mock at startup), and **review mode end-to-end** — all four workflows against
the mock with a fixed clock, plus the guard that refuses to invent an email for a live
calendar. Everything uses mocked HTTP / fake clients, so no network or API keys are
required.

---

## Project layout

```
app/
  config.py     settings from env / .env (LLM_PROVIDER + mock-calendar selection)
  calcom.py     async cal.com v2 client (httpx) — talks to the real cal.com
  mockcal.py    in-memory mock of that client (review mode; same interface)
  tools.py      tool schemas (Anthropic + OpenAI) + dispatch + localisation helpers
  prompt.py     the system prompt (shared across LLM providers)
  review.py     rule-based interpreter for the no-LLM review mode
  providers/
    base.py             provider interface + shared event protocol + fallback exception
    anthropic_provider.py   Claude (tool use + adaptive thinking + streaming)
    openai_provider.py      OpenAI-compatible (function calling + streaming)
    none_provider.py        no-LLM review mode (drives review.py)
    __init__.py             build_provider() — selection + graceful fallback
  agent.py      Assistant + Conversation (provider-agnostic; falls back to review mode)
  server.py     FastAPI: NDJSON chat stream + static web UI
web/            single-page chat UI (vanilla JS, no build step)
cli.py          terminal chat client (same engine)
run.py          launches the web server
tests/          unit tests (mocked HTTP / fake clients — no network or keys)
```

## cal.com v2 endpoints used

Each v2 endpoint pins its own `cal-api-version`; these are verified against the live
API and centralised in `app/calcom.py`.

| Operation        | Endpoint                          | `cal-api-version` |
| ---------------- | --------------------------------- | ----------------- |
| Profile          | `GET /me`                         | 2024-06-14        |
| Event types      | `GET /event-types`                | 2024-06-14        |
| Available slots  | `GET /slots`                      | 2024-09-04        |
| List bookings    | `GET /bookings`                   | 2026-05-01        |
| Create booking   | `POST /bookings`                  | 2026-02-25        |
| Cancel booking   | `POST /bookings/{uid}/cancel`     | 2026-02-25        |
| Reschedule       | `POST /bookings/{uid}/reschedule` | 2026-02-25        |

Request timestamps (slot `start`/`end`, booking `start`) are normalised to **UTC,
ending in `Z`** at the client boundary; friendly local labels are kept only for the
UI/model. `GET /bookings` exposes the cal.com filters (`afterStart`, `beforeEnd`,
`attendeeName`, `attendeeEmail`, `eventTypeId`, …) — both at the client and on the
`list_bookings` tool, so the model can narrow server-side instead of pulling everything.
A bare `YYYY-MM-DD` bound is resolved in the **owner's** timezone (`after_start` → that
local midnight; `before_end` → the next local midnight, exclusive) before being sent as
UTC, so "tomorrow" covers the whole local day and doesn't slip onto the wrong one.
Pagination follows the documented **cursor** protocol (`limit` + response
`pagination.hasMore` / `pagination.nextCursor`, passing `nextCursor` back as `cursor`),
de-dupes rows by `uid` (cursoring on a non-unique sort key can repeat a row at the page
boundary), and is capped at `MAX_BOOKING_PAGES`.

---

## Notes & trade-offs

- **Conversation state is in-memory**, keyed by session id. Fine for a single user /
  demo; a real deployment would persist it (e.g. Redis) and add auth.
- **Single account.** Profile + event types are loaded once and shared. The cal.com
  key scopes everything to one user, which matches the "your user" framing.
- **Confirmation is a hard, server-side gate** for all three mutations
  (create/cancel/reschedule): `dispatch` issues a one-time token — bound to the full
  mutation payload — on the first call and only mutates when that exact token returns on a
  *later* turn. The model can't fabricate approval or self-confirm within one turn; the
  prompt reinforces it, but the gate doesn't depend on the prompt. Pending tokens persist
  until consumed or the conversation is reset, so a clarifying question between the ask and
  the "yes" doesn't force a re-confirm.
- **Review mode never makes live writes — guaranteed by construction.** Whenever the
  effective provider is review mode — chosen via `LLM_PROVIDER=none`, downgraded at
  startup (missing key), or fallen back to at runtime (a key fails mid-session) — the
  calendar is the in-memory mock, never the live account, even if a real `CALCOM_API_KEY`
  is set. (Runtime fallback swaps in a fresh mock + context for the rest of the session.)
  The rule-based interpreter also never synthesises a placeholder `example.com` email for
  a live calendar. It handles the four workflows and close variants — not free-form chat;
  for real natural-language flexibility, plug in an LLM provider.
- **Secrets** are read only from the environment / `.env` (git-ignored) and are never
  logged, echoed in errors, or shown in the UI; example configs use placeholders.
- **What I'd add next:** richer slot rendering in the web UI (clickable time chips),
  choosing the meeting location, handling event types that require confirmation, and
  multi-user auth.
