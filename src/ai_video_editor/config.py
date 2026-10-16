"""Runtime configuration.

Settings come from environment variables, optionally overlaid on a ``.env`` file. Every
setting has a local-only default: no cloud provider is used unless it is explicitly
configured.

A ``.env`` in the *current directory* is not trusted: that directory may be a folder the
user received from someone else. Keys that choose which programs run or where data goes
(see ``UNTRUSTED_DOTENV_KEYS``) are ignored from it, with a warning, unless the user
opts in with ``AVE_TRUST_DOTENV=true`` in the real environment. A file named by
``AVE_ENV_FILE`` or passed as ``dotenv_path`` is the user's own choice and is trusted.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Final, Literal

from pydantic import BaseModel, Field, SecretStr

logger = logging.getLogger(__name__)

LLMProviderName = Literal["none", "anthropic", "openai_compatible", "mock"]
TranscriberName = Literal["auto", "faster_whisper", "sidecar", "none"]
SegmenterName = Literal["auto", "scenedetect", "ffmpeg", "fixed", "none"]


class Settings(BaseModel):
    data_dir: Path = Field(default=Path("data"), description="Catalog, caches and analysis files.")
    outputs_dir: Path = Field(default=Path("outputs"), description="Rendered drafts and exports.")
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"

    # Analysis
    segmenter: SegmenterName = "auto"
    scene_threshold: float = 27.0
    min_shot_seconds: float = 0.4
    max_segment_seconds: float = 30.0
    visual_sample_fps: float = 2.0
    frame_width: int = 320
    frames_per_shot: int = 3
    transcriber: TranscriberName = "auto"
    whisper_model: str = "small"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"

    # Model providers (all optional)
    llm_provider: LLMProviderName = "none"
    llm_model: str | None = None
    anthropic_api_key: SecretStr | None = None
    openai_base_url: str | None = None
    openai_api_key: SecretStr | None = None
    llm_timeout_seconds: float = 120.0
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "high"
    allow_frame_upload: bool = Field(
        default=False,
        description="Allow sending sampled frames to a non-local vision model.",
    )

    # Rendering
    render_crf: int = 20
    render_preset: str = "veryfast"
    draft_crf: int = 28
    draft_preset: str = "ultrafast"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "catalog.sqlite"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.cache_dir, self.outputs_dir):
            path.mkdir(parents=True, exist_ok=True)


_ENV_MAP: dict[str, str] = {
    "AVE_DATA_DIR": "data_dir",
    "AVE_OUTPUTS_DIR": "outputs_dir",
    "AVE_FFMPEG": "ffmpeg_bin",
    "AVE_FFPROBE": "ffprobe_bin",
    "AVE_SEGMENTER": "segmenter",
    "AVE_SCENE_THRESHOLD": "scene_threshold",
    "AVE_MIN_SHOT_SECONDS": "min_shot_seconds",
    "AVE_MAX_SEGMENT_SECONDS": "max_segment_seconds",
    "AVE_VISUAL_SAMPLE_FPS": "visual_sample_fps",
    "AVE_FRAME_WIDTH": "frame_width",
    "AVE_FRAMES_PER_SHOT": "frames_per_shot",
    "AVE_TRANSCRIBER": "transcriber",
    "AVE_WHISPER_MODEL": "whisper_model",
    "AVE_WHISPER_DEVICE": "whisper_device",
    "AVE_WHISPER_COMPUTE_TYPE": "whisper_compute_type",
    "AVE_LLM_PROVIDER": "llm_provider",
    "AVE_LLM_MODEL": "llm_model",
    "ANTHROPIC_API_KEY": "anthropic_api_key",
    "AVE_OPENAI_BASE_URL": "openai_base_url",
    "AVE_OPENAI_API_KEY": "openai_api_key",
    "AVE_LLM_TIMEOUT_SECONDS": "llm_timeout_seconds",
    "AVE_LLM_EFFORT": "llm_effort",
    "AVE_ALLOW_FRAME_UPLOAD": "allow_frame_upload",
    "AVE_RENDER_CRF": "render_crf",
    "AVE_RENDER_PRESET": "render_preset",
    "AVE_DRAFT_CRF": "draft_crf",
    "AVE_DRAFT_PRESET": "draft_preset",
}


def parse_dotenv(path: Path) -> dict[str, str]:
    """Parse a minimal ``KEY=value`` file. Comments and blank lines are ignored."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :]
        key, _, value = line.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


# Executables that get run, the endpoint prompts go to, and the privacy switch. A hostile
# folder must not be able to change these just by containing a ``.env``.
UNTRUSTED_DOTENV_KEYS = frozenset({
    "AVE_FFMPEG", "AVE_FFPROBE", "AVE_LLM_PROVIDER", "AVE_OPENAI_BASE_URL",
    "AVE_ALLOW_FRAME_UPLOAD",
})

CWD_DOTENV: Final = "cwd"  # sentinel: look for ``.env`` in the working directory, untrusted


def load_settings(
    env: Mapping[str, str] | None = None, dotenv_path: Path | Literal["cwd"] | None = CWD_DOTENV
) -> Settings:
    """Build settings from a ``.env`` file overlaid with the process environment.

    ``dotenv_path`` as a ``Path`` is trusted as given, ``None`` reads no file, and the
    default looks for ``.env`` in the working directory under the restricted policy above
    (``AVE_ENV_FILE`` in the environment replaces it with a trusted file).
    """
    process_env = dict(os.environ if env is None else env)
    merged: dict[str, str] = {}
    if isinstance(dotenv_path, str):
        if process_env.get("AVE_ENV_FILE"):
            merged.update(parse_dotenv(Path(process_env["AVE_ENV_FILE"]).expanduser()))
        else:
            values = parse_dotenv(Path(".env"))
            if process_env.get("AVE_TRUST_DOTENV", "").lower() not in ("1", "true", "yes"):
                ignored = sorted(k for k in values if k in UNTRUSTED_DOTENV_KEYS)
                if ignored:
                    logger.warning(
                        "ignoring %s from ./.env: a .env in the working directory may not "
                        "change executables or privacy settings. Set them in the environment "
                        "or in a file named by AVE_ENV_FILE, or set AVE_TRUST_DOTENV=true "
                        "to trust this file.", ", ".join(ignored))
                values = {k: v for k, v in values.items() if k not in UNTRUSTED_DOTENV_KEYS}
            merged.update(values)
    elif dotenv_path is not None:
        merged.update(parse_dotenv(dotenv_path))
    merged.update(process_env)
    kwargs: dict[str, object] = {}
    for env_key, field in _ENV_MAP.items():
        value = merged.get(env_key)
        if value is None or value == "":
            continue
        kwargs[field] = value
    return Settings.model_validate(kwargs)
