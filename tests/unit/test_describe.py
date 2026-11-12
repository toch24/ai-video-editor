from __future__ import annotations

from pathlib import Path

import pytest

from ai_video_editor.analysis.describe import describe_project
from ai_video_editor.domain.common import StageStatus
from ai_video_editor.domain.models import MediaAsset, Shot
from ai_video_editor.errors import ProviderError
from ai_video_editor.media.images import write_png
from ai_video_editor.planning.providers.mock import MockProvider
from tests.builders import Builder


def _project_with_frames(ws, tmp_path: Path):
    import numpy as np

    b = Builder(ws.repo)
    proj = b.project("d")
    asset = b.asset(proj, "beach.mp4", 6.0)
    shots = b.shots(asset, [0, 3, 6])
    for shot in shots:
        frame = write_png(tmp_path / f"{shot.id}.png", np.full((8, 8, 3), 128, dtype=np.uint8))
        shot.representative_frame_paths = [str(frame)]
    ws.repo.save_many(shots)
    return proj, asset


def test_describe_stores_validated_descriptions(ws, tmp_path: Path) -> None:
    proj, asset = _project_with_frames(ws, tmp_path)
    provider = MockProvider(lambda *a: {
        "description": "Waves rolling onto a sandy beach.", "shot_type": "wide",
        "camera_motion": "static", "tags": ["Beach", "waves", " "], "has_people": True,
        "has_text_on_screen": False})
    counts = describe_project(ws, proj, provider)
    assert counts == {"described": 2, "skipped": 0, "failed": 0}
    shot = ws.repo.list(Shot, media_asset_id=asset.id)[0]
    assert shot.visual_description == "Waves rolling onto a sandy beach."
    assert shot.tags == ["beach", "waves", "people"]
    assert len(provider.calls[0]["images"]) == 1
    stage = ws.repo.get(MediaAsset, asset.id).analysis["describe"]
    assert stage.status == StageStatus.COMPLETE and stage.model == "mock-1"
    assert describe_project(ws, proj, provider)["skipped"] == 1


def test_cloud_vision_requires_explicit_frame_upload(ws, tmp_path: Path) -> None:
    proj, _ = _project_with_frames(ws, tmp_path)
    provider = MockProvider([])
    provider.is_local = False
    with pytest.raises(ProviderError, match="AVE_ALLOW_FRAME_UPLOAD"):
        describe_project(ws, proj, provider)
    assert provider.calls == []
