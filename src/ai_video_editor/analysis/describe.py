"""Optional stage: structured visual descriptions of shots from a vision-capable model.

Frames are sent to a non-local model only when ``AVE_ALLOW_FRAME_UPLOAD=true``. Output
is validated against a schema and stored with provider/model provenance on the asset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ai_video_editor.domain.common import StageResult, StageStatus, utcnow
from ai_video_editor.domain.models import MediaAsset, MediaRole, Project, Shot
from ai_video_editor.errors import ProviderError
from ai_video_editor.planning.providers.base import LLMProvider
from ai_video_editor.workspace import Workspace

ShotType = Literal["extreme_wide", "wide", "medium", "close", "extreme_close", "aerial", "pov",
                   "screen", "other"]
CameraMotion = Literal["static", "pan", "tilt", "handheld", "tracking", "zoom", "unknown"]

SYSTEM = ("You describe video shots for an editor's searchable catalog. Be literal and brief; "
          "describe what is visible, not what might be happening off screen.")


class ShotDescription(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str = Field(description="One sentence, under 25 words.")
    shot_type: ShotType
    camera_motion: CameraMotion
    tags: list[str] = Field(description="Up to 8 lowercase keywords.")
    has_people: bool
    has_text_on_screen: bool


def describe_project(ws: Workspace, project: Project, provider: LLMProvider, *,
                     force: bool = False, limit: int | None = None) -> dict[str, int]:
    if not provider.supports_images:
        raise ProviderError(f"provider {provider.name} cannot read images")
    if not provider.is_local and not ws.settings.allow_frame_upload:
        raise ProviderError("frames would leave this machine; set AVE_ALLOW_FRAME_UPLOAD=true "
                            "to allow it for this provider")
    counts = {"described": 0, "skipped": 0, "failed": 0}
    assets = [a for a in ws.assets(project.id, usable_only=True)
              if a.role == MediaRole.FOOTAGE and a.has_video]
    for asset in assets:
        if asset.stage_complete("describe") and not force:
            counts["skipped"] += 1
            continue
        shots = sorted(ws.repo.list(Shot, media_asset_id=asset.id), key=lambda s: s.index)
        failures = 0
        for shot in shots:
            if limit is not None and counts["described"] >= limit:
                break
            frames = [Path(p) for p in shot.representative_frame_paths if Path(p).exists()][:3]
            if not frames:
                continue
            context = f"File: {asset.filename}. Shot {shot.index}, {shot.duration_seconds:.1f}s."
            if shot.transcript_text:
                context += f" Speech: {shot.transcript_text[:200]}"
            try:
                result = provider.generate(system=SYSTEM, prompt=context + "\nDescribe the shot.",
                                           schema=ShotDescription, images=frames)
            except ProviderError:
                failures += 1
                counts["failed"] += 1
                continue
            shot.visual_description = result.description
            shot.shot_type = result.shot_type
            shot.camera_motion = result.camera_motion
            shot.tags = sorted({t.strip().lower() for t in result.tags if t.strip()})[:8]
            if result.has_people:
                shot.tags.append("people")
            ws.repo.save(shot)
            counts["described"] += 1
        _record(ws, asset, provider, failures, len(shots))
    return counts


def _record(ws: Workspace, asset: MediaAsset, provider: LLMProvider, failures: int,
            total: int) -> None:
    status = StageStatus.COMPLETE if failures == 0 else StageStatus.FAILED
    asset.analysis["describe"] = StageResult(
        status=status, method=f"vision:{provider.name}", model=provider.model,
        error=f"{failures} of {total} shots failed" if failures else None,
        updated_at=utcnow(),
    )
    ws.repo.save(asset)
