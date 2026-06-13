"""Launch the web UI + chat API.

    python run.py

Then open http://127.0.0.1:8000
"""
from __future__ import annotations

import uvicorn

from app.config import settings

if __name__ == "__main__":
    # Nothing is hard-required: with no cal.com key it runs the mock calendar, and
    # the LLM provider degrades to review mode. (Keys are never printed.)
    print(
        f"Cal Assistant · provider={settings.llm_provider} · calendar={settings.calendar_mode()} "
        f"→ http://{settings.host}:{settings.port}"
    )
    uvicorn.run("app.server:app", host=settings.host, port=settings.port, log_level="info")
