"""LLM providers behind one interface, selected by configuration."""

from __future__ import annotations

from ai_video_editor.config import Settings
from ai_video_editor.errors import ProviderError
from ai_video_editor.planning.providers.base import LLMProvider


def get_provider(settings: Settings) -> LLMProvider | None:
    """The configured provider, or ``None`` when no LLM is configured."""
    choice = settings.llm_provider
    if choice == "none":
        return None
    if choice == "anthropic":
        from ai_video_editor.planning.providers.anthropic_provider import AnthropicProvider

        key = settings.anthropic_api_key.get_secret_value() if settings.anthropic_api_key \
            else None
        return AnthropicProvider(api_key=key, model=settings.llm_model,
                                 timeout=settings.llm_timeout_seconds, effort=settings.llm_effort)
    if choice == "openai_compatible":
        from ai_video_editor.planning.providers.local_openai import (
            LocalOpenAICompatibleProvider,
        )

        if not settings.openai_base_url:
            raise ProviderError("set AVE_OPENAI_BASE_URL for the openai_compatible provider")
        key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else None
        return LocalOpenAICompatibleProvider(base_url=settings.openai_base_url,
                                             model=settings.llm_model, api_key=key,
                                             timeout=settings.llm_timeout_seconds)
    raise ProviderError(f"provider '{choice}' cannot be constructed from settings")


__all__ = ["LLMProvider", "get_provider"]
