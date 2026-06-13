"""Terminal chat client for the cal.com scheduling assistant.

    python cli.py

Uses the same Assistant/Conversation engine as the web UI.
"""
from __future__ import annotations

import asyncio
import sys

from app.agent import Assistant

DIM = "\033[2m"
GREEN = "\033[32m"
BOLD = "\033[1m"
RED = "\033[31m"
RESET = "\033[0m"

TOOL_LABELS = {
    "find_available_slots": "checking availability",
    "list_bookings": "looking at your calendar",
    "create_booking": "booking the event",
    "cancel_booking": "cancelling the event",
    "reschedule_booking": "moving the event",
}


async def main() -> None:
    assistant = Assistant()
    try:
        ctx = await assistant.ensure_loaded()
    except Exception as exc:  # bad keys / network
        print(f"{RED}Startup failed: {exc}{RESET}")
        sys.exit(1)

    conversation = assistant.new_conversation()
    print(f"{BOLD}Cal Assistant{RESET} {DIM}· {ctx.user_name} · {ctx.time_zone} · llm: {assistant.provider.name}{RESET}")
    print(f"{DIM}Book, reschedule, cancel, or list events in plain English. Ctrl-C to quit.{RESET}\n")

    try:
        while True:
            try:
                user = (await asyncio.to_thread(input, f"{BOLD}you ›{RESET} ")).strip()
            except EOFError:
                break
            if not user:
                continue
            if user.lower() in {"exit", "quit"}:
                break

            sys.stdout.write(f"{GREEN}cal ›{RESET} ")
            sys.stdout.flush()
            in_text = False
            async for event in conversation.send(user):
                kind = event["type"]
                if kind == "tool_call":
                    label = TOOL_LABELS.get(event["name"], event["name"])
                    sys.stdout.write(f"\n  {DIM}· {label}…{RESET}")
                    sys.stdout.flush()
                elif kind == "tool_result":
                    ok = not (isinstance(event["result"], dict) and event["result"].get("error"))
                    sys.stdout.write(f" {GREEN if ok else RED}{'✓' if ok else '✕'}{RESET}")
                    sys.stdout.flush()
                    in_text = False
                elif kind == "text":
                    if not in_text:
                        sys.stdout.write("\n  ")
                        in_text = True
                    sys.stdout.write(event["text"].replace("\n", "\n  "))
                    sys.stdout.flush()
                elif kind == "error":
                    sys.stdout.write(f"\n  {RED}⚠ {event['text']}{RESET}")
            print("\n")
    except KeyboardInterrupt:
        pass
    finally:
        await assistant.aclose()
        print(f"\n{DIM}Bye.{RESET}")


if __name__ == "__main__":
    asyncio.run(main())
