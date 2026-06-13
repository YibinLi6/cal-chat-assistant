"""FastAPI app: a streaming chat endpoint over the Assistant, plus the web UI.

The chat endpoint streams newline-delimited JSON (NDJSON) events so the browser
can render assistant text token-by-token and show tool activity live.
"""
from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .agent import Assistant, Conversation

WEB_DIR = Path(__file__).resolve().parent.parent / "web"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.assistant = Assistant()
    app.state.sessions = {}
    try:
        # Surface bad credentials at startup rather than on the first message.
        await app.state.assistant.ensure_loaded()
        yield
    finally:
        await app.state.assistant.aclose()


app = FastAPI(title="Cal.com Chat Assistant", lifespan=lifespan)


class ChatRequest(BaseModel):
    session_id: str
    message: str


class ResetRequest(BaseModel):
    session_id: str


def _conversation(app: FastAPI, session_id: str) -> Conversation:
    sessions = app.state.sessions
    if session_id not in sessions:
        sessions[session_id] = app.state.assistant.new_conversation()
    return sessions[session_id]


@app.get("/api/context")
async def context():
    ctx = await app.state.assistant.ensure_loaded()
    return {
        "provider": app.state.assistant.provider.name,
        "calendar": app.state.assistant.calendar,
        "user_name": ctx.user_name,
        "user_email": ctx.user_email,
        "time_zone": ctx.time_zone,
        "event_types": [
            {"id": et.id, "title": et.title, "length_minutes": et.length_minutes, "hidden": et.hidden}
            for et in ctx.event_types
        ],
    }


@app.post("/api/chat")
async def chat(req: ChatRequest):
    conversation = _conversation(app, req.session_id)

    async def gen():
        async for event in conversation.send(req.message):
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return StreamingResponse(gen(), media_type="application/x-ndjson")


@app.post("/api/reset")
async def reset(req: ResetRequest):
    if req.session_id in app.state.sessions:
        app.state.sessions[req.session_id].reset()
    return {"ok": True}


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


app.mount("/", StaticFiles(directory=WEB_DIR), name="static")
