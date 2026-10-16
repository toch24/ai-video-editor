"""Environment checks reported by ``ave doctor``."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from dataclasses import dataclass

from ai_video_editor.config import Settings


@dataclass
class Check:
    name: str
    ok: bool
    required: bool
    detail: str


OPTIONAL_PACKAGES: dict[str, str] = {
    "scenedetect": "shot detection with PySceneDetect (else FFmpeg scdet)",
    "librosa": "beat/onset tracking with librosa (else built-in numpy tracker)",
    "faster_whisper": "local speech transcription (else sidecar .srt/.vtt only)",
    "anthropic": "Anthropic LLM/vision provider",
}

FFMPEG_FILTERS = ("xfade", "acrossfade", "subtitles", "scdet", "ebur128", "blackdetect")


def _version_line(binary: str) -> str:
    try:
        out = subprocess.run(
            [binary, "-version"], capture_output=True, text=True, timeout=10
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"
    return out.splitlines()[0] if out else "unknown version"


def _ffmpeg_filters(binary: str) -> set[str]:
    try:
        out = subprocess.run(
            [binary, "-hide_banner", "-filters"], capture_output=True, text=True, timeout=10
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return set()
    names = set()
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 3 and "->" in parts[2]:
            names.add(parts[1])
    return names


def has_package(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def run_checks(settings: Settings) -> list[Check]:
    checks: list[Check] = []
    py_ok = sys.version_info >= (3, 11)
    checks.append(Check("python", py_ok, True, sys.version.split()[0]))

    for label, binary in (("ffmpeg", settings.ffmpeg_bin), ("ffprobe", settings.ffprobe_bin)):
        found = shutil.which(binary) is not None
        checks.append(
            Check(label, found, True, _version_line(binary) if found else f"'{binary}' not found")
        )

    if shutil.which(settings.ffmpeg_bin):
        filters = _ffmpeg_filters(settings.ffmpeg_bin)
        for name in FFMPEG_FILTERS:
            checks.append(
                Check(
                    f"ffmpeg filter {name}",
                    name in filters,
                    False,
                    "available" if name in filters else "missing (feature degrades)",
                )
            )

    try:
        import opentimelineio as otio

        adapters = sorted(otio.adapters.available_adapter_names())
        checks.append(Check("opentimelineio", True, True, f"{otio.__version__}: {adapters}"))
    except Exception as exc:  # pragma: no cover - import failure path
        checks.append(Check("opentimelineio", False, True, str(exc)))

    for pkg, purpose in OPTIONAL_PACKAGES.items():
        present = has_package(pkg)
        checks.append(
            Check(pkg, present, False, purpose if present else f"not installed: {purpose}")
        )

    provider = settings.llm_provider
    if provider == "none":
        detail = "no LLM configured; the deterministic planner is used"
        ok = True
    elif provider == "anthropic":
        ok = settings.anthropic_api_key is not None and has_package("anthropic")
        detail = "configured" if ok else "needs ANTHROPIC_API_KEY and the 'anthropic' extra"
    elif provider == "openai_compatible":
        ok = bool(settings.openai_base_url)
        detail = settings.openai_base_url or "needs AVE_OPENAI_BASE_URL"
    else:
        ok, detail = True, provider
    checks.append(Check(f"llm provider ({provider})", ok, False, detail))
    return checks
