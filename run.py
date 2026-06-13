"""Launch the web UI + chat API.

    python run.py

Then open http://127.0.0.1:8000
"""
from __future__ import annotations

import uvicorn

from app.config import settings
from app.providers import NoneProvider, build_provider

if __name__ == "__main__":
    # Nothing is hard-required: with no cal.com key it runs the mock calendar, and
    # the LLM provider degrades to review mode. (Keys are never printed.)
    provider = build_provider(settings)
    # Review mode (chosen or fallen back to) always runs on the mock calendar.
    calendar = "mock" if settings.use_mock_calcom() or isinstance(provider, NoneProvider) else "live"
    print(
        f"Cal Assistant · provider={provider.name} · calendar={calendar} "
        f"→ http://{settings.host}:{settings.port}"
    )
    uvicorn.run("app.server:app", host=settings.host, port=settings.port, log_level="info")
