"""OpenAI-compatible provider — works with Agnes AI, OpenRouter, local servers, etc.

Uses the official `openai` SDK pointed at a custom `base_url`, so any endpoint that
speaks the OpenAI Chat Completions + function-calling protocol works unchanged. The
same cal.com tools and dispatch layer are reused via the OpenAI tool schema.
"""
from __future__ import annotations

import json
from datetime import datetime
from typing import Any, AsyncIterator
from zoneinfo import ZoneInfo

import openai
from openai import AsyncOpenAI

from ..calcom import CalComClient
from ..prompt import build_system_prompt
from ..tools import ConfirmationStore, SessionContext, dispatch, openai_tools
from .base import MAX_TOOL_ITERATIONS, LLMProvider, ProviderUnavailable


class OpenAICompatibleProvider(LLMProvider):
    name = "openai_compatible"

    def __init__(self, api_key: str, base_url: str, model: str, *, client: Any | None = None) -> None:
        self._client = client or AsyncOpenAI(api_key=api_key, base_url=base_url)
        self._model = model

    async def run_turn(
        self, history: list[Any], user_text: str, *, ctx: SessionContext, cal: CalComClient,
        confirmations: ConfirmationStore | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        history.append({"role": "user", "content": user_text})

        for _ in range(MAX_TOOL_ITERATIONS):
            system = build_system_prompt(ctx, datetime.now(ZoneInfo(ctx.time_zone)))
            messages = [{"role": "system", "content": system}, *history]

            text_parts: list[str] = []
            tool_calls: dict[int, dict[str, str]] = {}
            try:
                stream = await self._client.chat.completions.create(
                    model=self._model,
                    messages=messages,
                    tools=openai_tools(),
                    stream=True,
                )
                async for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta
                    if getattr(delta, "content", None):
                        text_parts.append(delta.content)
                        yield {"type": "text", "text": delta.content}
                    for tc in getattr(delta, "tool_calls", None) or []:
                        slot = tool_calls.setdefault(tc.index, {"id": "", "name": "", "arguments": ""})
                        if tc.id:
                            slot["id"] = tc.id
                        if tc.function and tc.function.name:
                            slot["name"] = tc.function.name
                        if tc.function and tc.function.arguments:
                            slot["arguments"] += tc.function.arguments
            except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
                raise ProviderUnavailable(f"OpenAI-compatible auth failed: {_msg(exc)}") from exc
            except (openai.APIConnectionError, openai.NotFoundError) as exc:
                raise ProviderUnavailable(f"OpenAI-compatible endpoint unavailable: {_msg(exc)}") from exc
            except openai.APIStatusError as exc:
                if exc.status_code in (401, 403, 404):
                    raise ProviderUnavailable(f"OpenAI-compatible endpoint error: {_msg(exc)}") from exc
                raise

            # Assemble the assistant message (OpenAI shape) and append to history.
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": "".join(text_parts) or None}
            if tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc["id"] or f"call_{i}",
                        "type": "function",
                        "function": {"name": tc["name"], "arguments": tc["arguments"] or "{}"},
                    }
                    for i, tc in enumerate(tool_calls[idx] for idx in sorted(tool_calls))
                ]
            history.append(assistant_msg)

            if not tool_calls:
                yield {"type": "done"}
                return

            for call in assistant_msg["tool_calls"]:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                yield {"type": "tool_call", "name": name, "input": args}
                result = await dispatch(name, args, client=cal, ctx=ctx, confirmations=confirmations)
                yield {"type": "tool_result", "name": name, "result": result}
                history.append(
                    {"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result, ensure_ascii=False)}
                )

        yield {"type": "text", "text": "\n\n(Stopped after several steps — could you clarify what you'd like me to do?)"}
        yield {"type": "done"}


def _msg(exc: Exception) -> str:
    return str(exc).splitlines()[0] if str(exc) else type(exc).__name__
