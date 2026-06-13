"""Anthropic (Claude) provider — tool use + adaptive thinking + streaming."""
from __future__ import annotations

from datetime import datetime
from typing import Any, AsyncIterator
from zoneinfo import ZoneInfo

import anthropic
from anthropic import AsyncAnthropic

from ..calcom import CalComClient
from ..prompt import build_system_prompt
from ..tools import TOOLS, ConfirmationStore, SessionContext, dispatch
from .base import MAX_TOOL_ITERATIONS, LLMProvider, ProviderUnavailable


class AnthropicProvider(LLMProvider):
    name = "anthropic"

    def __init__(self, api_key: str, model: str, *, client: AsyncAnthropic | None = None) -> None:
        self._client = client or AsyncAnthropic(api_key=api_key)
        self._model = model

    async def run_turn(
        self, history: list[Any], user_text: str, *, ctx: SessionContext, cal: CalComClient,
        confirmations: ConfirmationStore | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        history.append({"role": "user", "content": user_text})

        for _ in range(MAX_TOOL_ITERATIONS):
            system = build_system_prompt(ctx, datetime.now(ZoneInfo(ctx.time_zone)))
            try:
                async with self._client.messages.stream(
                    model=self._model,
                    max_tokens=4096,
                    system=system,
                    tools=TOOLS,
                    thinking={"type": "adaptive"},
                    messages=history,
                ) as stream:
                    async for event in stream:
                        if event.type == "content_block_start" and event.content_block.type == "thinking":
                            yield {"type": "status", "text": "thinking"}
                        elif event.type == "content_block_delta" and event.delta.type == "text_delta":
                            yield {"type": "text", "text": event.delta.text}
                    final = await stream.get_final_message()
            except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as exc:
                raise ProviderUnavailable(f"Anthropic auth failed: {_msg(exc)}") from exc
            except (anthropic.APIConnectionError, anthropic.NotFoundError) as exc:
                raise ProviderUnavailable(f"Anthropic endpoint unavailable: {_msg(exc)}") from exc
            except anthropic.APIStatusError as exc:
                # bad key/model/permission → fall back to review mode; transient (429/5xx)
                # surfaces as a normal error so the LLM isn't lost for the whole session.
                if exc.status_code in (401, 403, 404):
                    raise ProviderUnavailable(f"Anthropic endpoint error: {_msg(exc)}") from exc
                raise

            history.append({"role": "assistant", "content": final.content})
            tool_uses = [b for b in final.content if b.type == "tool_use"]
            if final.stop_reason != "tool_use" or not tool_uses:
                yield {"type": "done"}
                return

            results = []
            for tu in tool_uses:
                yield {"type": "tool_call", "name": tu.name, "input": tu.input}
                result = await dispatch(tu.name, tu.input, client=cal, ctx=ctx, confirmations=confirmations)
                yield {"type": "tool_result", "name": tu.name, "result": result}
                results.append({"type": "tool_result", "tool_use_id": tu.id, "content": _json(result)})
            history.append({"role": "user", "content": results})

        yield {"type": "text", "text": "\n\n(Stopped after several steps — could you clarify what you'd like me to do?)"}
        yield {"type": "done"}


def _json(obj: Any) -> str:
    import json

    return json.dumps(obj, ensure_ascii=False)


def _msg(exc: Exception) -> str:
    """First line of an exception message — keeps fallback reasons short and key-free."""
    return str(exc).splitlines()[0] if str(exc) else type(exc).__name__
