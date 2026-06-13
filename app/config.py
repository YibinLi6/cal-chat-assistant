"""Application configuration, loaded from the environment / a local .env file."""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ── cal.com (always required) ────────────────────────────────────────────
    calcom_api_key: str = ""
    calcom_base_url: str = "https://api.cal.com/v2"

    # ── LLM provider selection ───────────────────────────────────────────────
    # anthropic | openai_compatible | none
    llm_provider: str = "anthropic"

    # Anthropic (Claude) provider
    anthropic_api_key: str = ""
    cal_model: str = "claude-opus-4-8"

    # OpenAI-compatible provider (Agnes AI, OpenRouter, local servers, …)
    openai_compatible_api_key: str = ""
    openai_compatible_base_url: str = ""
    openai_compatible_model: str = ""

    # ── web server ───────────────────────────────────────────────────────────
    host: str = "127.0.0.1"
    port: int = 8000

    def use_mock_calcom(self) -> bool:
        """No (or 'mock') cal.com key → use the in-memory mock calendar (review mode)."""
        return (not self.calcom_api_key) or self.calcom_api_key.strip().lower() == "mock"

    def calendar_mode(self) -> str:
        return "mock" if self.use_mock_calcom() else "live"


settings = Settings()
