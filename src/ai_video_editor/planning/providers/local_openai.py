"""Adapter for local, OpenAI-compatible chat servers (Ollama, LM Studio, llama.cpp, vLLM).

Intended for keeping everything on the user's machine with an open-weights model. It
is not used to reach Claude; the Anthropic adapter uses the official SDK.
"""

from __future__ import annotations

import ipaddress
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from pydantic import ValidationError

from ai_video_editor.errors import ProviderError
from ai_video_editor.planning.providers.base import T, encode_image


def is_loopback_host(host: str) -> bool:
    """True only for ``localhost`` and loopback addresses (127.0.0.0/8, ::1)."""
    if host.lower().rstrip(".") == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


# Loopback servers are contacted directly: honoring http_proxy would hand the prompts,
# frames and API key to whatever proxy the machine is configured with.
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class LocalOpenAICompatibleProvider:
    name = "openai_compatible"
    supports_images = True

    def __init__(self, *, base_url: str, model: str | None, api_key: str | None = None,
                 timeout: float = 120.0):
        if not model:
            raise ProviderError("set AVE_LLM_MODEL to the local model name (e.g. 'qwen2.5:14b')")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.is_local = is_loopback_host(urlparse(self.base_url).hostname or "")

    def generate(self, *, system: str, prompt: str, schema: type[T],
                 images: list[Path] | None = None) -> T:
        user: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for path in images or []:
            media_type, data = encode_image(path)
            user.append({"type": "image_url",
                         "image_url": {"url": f"data:{media_type};base64,{data}"}})
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema(),
                                "strict": True},
            },
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(f"{self.base_url}/chat/completions",
                                     data=json.dumps(body).encode(), headers=headers)
        try:
            opener = _DIRECT if self.is_local else urllib.request.build_opener()
            with opener.open(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            raise ProviderError(f"model server returned {exc.code}: "
                                f"{exc.read().decode(errors='replace')[:300]}") from exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise ProviderError(f"could not reach the model server at {self.base_url}: {exc}"
                                ) from exc
        try:
            text = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderError("model server response had no message content") from exc
        try:
            return schema.model_validate_json(_strip_fences(text))
        except ValidationError as exc:
            raise ProviderError(f"model output did not match the schema: {exc}") from exc


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    return text.strip()
