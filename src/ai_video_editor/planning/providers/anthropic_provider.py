"""Anthropic (Claude) adapter using the official SDK's structured outputs.

Requires the ``anthropic`` extra and credentials (``ANTHROPIC_API_KEY``, or an
``ant auth login`` profile). This is a cloud provider: prompts (and frames, when frame
upload is allowed) leave the machine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ai_video_editor.errors import ProviderError
from ai_video_editor.planning.providers.base import T, encode_image

DEFAULT_MODEL = "claude-opus-5-5"
# Models that accept the server-side refusal fallback in its "default" form.
_FALLBACK_MODELS = {"claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}
# Models that accept output_config.effort.
_EFFORT_MODELS = {
    "claude-fable-5-1", "claude-fable-5", "claude-opus-5-5", "claude-opus-5", "claude-opus-4-8",
    "claude-opus-4-7", "claude-opus-4-6", "claude-sonnet-5-5", "claude-sonnet-5",
    "claude-sonnet-4-6", "claude-haiku-5-5",
}


class AnthropicProvider:
    name = "anthropic"
    is_local = False
    supports_images = True

    def __init__(self, *, api_key: str | None = None, model: str | None = None,
                 timeout: float = 120.0, effort: str = "high", max_tokens: int = 16000):
        try:
            import anthropic
        except ImportError as exc:
            raise ProviderError("install the 'anthropic' extra to use the Anthropic provider"
                                ) from exc
        self._sdk = anthropic
        self.model = model or DEFAULT_MODEL
        self.effort = effort
        self.max_tokens = max_tokens
        self.served_by: str | None = None
        kwargs: dict[str, Any] = {"timeout": timeout}
        if api_key:
            kwargs["api_key"] = api_key
        self.client = anthropic.Anthropic(**kwargs)

    def generate(self, *, system: str, prompt: str, schema: type[T],
                 images: list[Path] | None = None) -> T:
        sdk = self._sdk
        content: list[dict[str, Any]] = []
        for path in images or []:
            media_type, data = encode_image(path)
            content.append({"type": "image",
                            "source": {"type": "base64", "media_type": media_type, "data": data}})
        content.append({"type": "text", "text": prompt})
        request: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": content}],
            "output_format": schema,
        }
        if self.model in _EFFORT_MODELS:
            request["output_config"] = {"effort": self.effort}
        response: Any
        try:
            if self.model in _FALLBACK_MODELS:
                response = self.client.beta.messages.parse(
                    **request, betas=["server-side-fallback-2026-07-01"], fallbacks="default")
            else:
                response = self.client.messages.parse(**request)
        except (sdk.AuthenticationError, sdk.PermissionDeniedError) as exc:
            raise ProviderError("Anthropic rejected the credentials; check ANTHROPIC_API_KEY "
                                f"({exc.message})") from exc
        except sdk.NotFoundError as exc:
            raise ProviderError(f"unknown Anthropic model '{self.model}'") from exc
        except sdk.BadRequestError as exc:
            raise ProviderError(f"Anthropic rejected the request: {exc.message}") from exc
        except sdk.RateLimitError as exc:
            raise ProviderError("Anthropic rate limit reached; retry later") from exc
        except sdk.APIStatusError as exc:
            raise ProviderError(f"Anthropic API error {exc.status_code}: {exc.message}") from exc
        except sdk.APIConnectionError as exc:
            raise ProviderError(f"could not reach the Anthropic API: {exc}") from exc

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise ProviderError(f"the model declined the request (category: {category})")
        if response.stop_reason == "max_tokens":
            raise ProviderError("the model's answer was cut off (max_tokens)")
        parsed = response.parsed_output
        if parsed is None:
            raise ProviderError("the model returned no structured output")
        self.served_by = response.model
        return parsed
