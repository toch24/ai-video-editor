"""Provider-neutral interface for structured LLM calls.

Every provider returns a validated Pydantic object or raises ``ProviderError``. Callers
never receive free text, shell commands or file paths from a model.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


class LLMProvider(Protocol):
    name: str
    model: str
    is_local: bool  # False means data leaves the machine
    supports_images: bool

    def generate(self, *, system: str, prompt: str, schema: type[T],
                 images: list[Path] | None = None) -> T: ...


def encode_image(path: Path) -> tuple[str, str]:
    """Return (media_type, base64 data) for a small frame image."""
    media_type = IMAGE_TYPES.get(path.suffix.lower())
    if media_type is None:
        raise ValueError(f"unsupported image type: {path.name}")
    return media_type, base64.standard_b64encode(path.read_bytes()).decode("ascii")
