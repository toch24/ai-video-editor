"""Scripted provider for tests: no network, fully deterministic."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from ai_video_editor.errors import ProviderError
from ai_video_editor.planning.providers.base import T

Responder = Callable[[str, str, type[Any], list[Path]], Any]


class MockProvider:
    name = "mock"
    model = "mock-1"
    is_local = True
    supports_images = True

    def __init__(self, responses: list[Any] | Responder):
        self._responses = responses
        self.calls: list[dict[str, Any]] = []

    def generate(self, *, system: str, prompt: str, schema: type[T],
                 images: list[Path] | None = None) -> T:
        self.calls.append({"system": system, "prompt": prompt, "schema": schema,
                           "images": list(images or [])})
        if callable(self._responses):
            value = self._responses(system, prompt, schema, list(images or []))
        else:
            if not self._responses:
                raise ProviderError("mock provider has no more responses")
            value = self._responses.pop(0)
        if isinstance(value, Exception):
            raise value
        if isinstance(value, schema):
            return value
        if isinstance(value, str):
            return schema.model_validate_json(value)
        return schema.model_validate(value)
