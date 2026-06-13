"""Provider selection.

`build_provider` turns the configured `LLM_PROVIDER` into a concrete provider, and
**never raises**: if the requested provider is missing credentials or fails to
construct, it falls back to the `none` provider with an explanatory reason so the
app keeps running.
"""
from __future__ import annotations

from ..config import Settings
from .anthropic_provider import AnthropicProvider
from .base import LLMProvider, ProviderUnavailable
from .none_provider import NoneProvider
from .openai_provider import OpenAICompatibleProvider

__all__ = [
    "LLMProvider",
    "ProviderUnavailable",
    "AnthropicProvider",
    "OpenAICompatibleProvider",
    "NoneProvider",
    "build_provider",
]


def build_provider(settings: Settings) -> LLMProvider:
    provider = (settings.llm_provider or "anthropic").strip().lower()
    try:
        if provider == "anthropic":
            if not settings.anthropic_api_key:
                return NoneProvider("LLM_PROVIDER=anthropic but ANTHROPIC_API_KEY is not set")
            return AnthropicProvider(api_key=settings.anthropic_api_key, model=settings.cal_model)

        if provider == "openai_compatible":
            missing = [
                name
                for name, value in (
                    ("OPENAI_COMPATIBLE_API_KEY", settings.openai_compatible_api_key),
                    ("OPENAI_COMPATIBLE_BASE_URL", settings.openai_compatible_base_url),
                    ("OPENAI_COMPATIBLE_MODEL", settings.openai_compatible_model),
                )
                if not value
            ]
            if missing:
                return NoneProvider(
                    "LLM_PROVIDER=openai_compatible but missing: " + ", ".join(missing)
                )
            return OpenAICompatibleProvider(
                api_key=settings.openai_compatible_api_key,
                base_url=settings.openai_compatible_base_url,
                model=settings.openai_compatible_model,
            )

        if provider == "none":
            return NoneProvider()  # intentional review mode — no apologetic note

        return NoneProvider(f"Unknown LLM_PROVIDER '{settings.llm_provider}'")
    except Exception as exc:  # never let provider construction crash the app
        return NoneProvider(f"Failed to initialise provider '{provider}': {exc}")
