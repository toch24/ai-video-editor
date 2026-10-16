from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from ai_video_editor.config import load_settings, parse_dotenv
from ai_video_editor.domain.common import Provenance, StageResult, StageStatus, new_id
from ai_video_editor.domain.models import EditExample, MediaAsset, Project
from ai_video_editor.domain.plan import EditPlan, PlanClip, PlannerInfo, Track
from ai_video_editor.domain.profile import (
    Confidence,
    CreatorProfile,
    Distribution,
    EditDriver,
    Ordering,
    confidence_for,
)
from ai_video_editor.errors import NotFoundError, PathNotAllowedError
from ai_video_editor.storage.repository import Repository
from ai_video_editor.workspace import ensure_within


def test_dotenv_and_env_precedence(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\nAVE_DATA_DIR=/tmp/x\nexport AVE_LLM_PROVIDER='openai_compatible'\n"
        "AVE_SCENE_THRESHOLD=31.5\n",
        encoding="utf-8",
    )
    assert parse_dotenv(env_file)["AVE_LLM_PROVIDER"] == "openai_compatible"
    settings = load_settings(env={"AVE_DATA_DIR": "/tmp/y"}, dotenv_path=env_file)
    assert settings.data_dir == Path("/tmp/y")  # process env wins
    assert settings.llm_provider == "openai_compatible"
    assert settings.scene_threshold == pytest.approx(31.5)


def test_defaults_are_local_only() -> None:
    settings = load_settings(env={}, dotenv_path=None)
    assert settings.llm_provider == "none"
    assert settings.allow_frame_upload is False


def test_secret_is_not_printed() -> None:
    settings = load_settings(env={"ANTHROPIC_API_KEY": "sk-secret"}, dotenv_path=None)
    assert "sk-secret" not in repr(settings)
    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "sk-secret"


def test_confidence_never_high_from_one_or_two_projects() -> None:
    assert confidence_for(500, 1) == Confidence.LOW
    assert confidence_for(500, 2) == Confidence.LOW
    assert confidence_for(500, 4) == Confidence.MEDIUM
    assert confidence_for(5, 10) == Confidence.LOW
    assert confidence_for(40, 8) == Confidence.HIGH
    assert confidence_for(0, 3) == Confidence.NONE


def test_distribution_quantiles() -> None:
    dist = Distribution.from_values([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert dist is not None
    assert dist.n == 10
    assert dist.median == pytest.approx(5.5)
    assert dist.quantile(0.5) == pytest.approx(5.5)
    assert dist.quantile(0.0) == 1 and dist.quantile(1.0) == 10
    assert Distribution.from_values([]) is None


def _plan(clips: list[PlanClip]) -> EditPlan:
    return EditPlan(
        id="plan_1",
        project_id="proj_1",
        planner=PlannerInfo(name="test", version="1"),
        driver=EditDriver.VISUAL,
        ordering=Ordering.CHRONOLOGICAL,
        target_duration_seconds=10,
        clips=clips,
    )


def test_plan_schema_is_strict_and_computes_times() -> None:
    clip = PlanClip(id="c1", media_asset_id="a", source_start_seconds=1.0,
                    source_end_seconds=3.0, timeline_start_seconds=0.0, speed=2.0)
    assert clip.timeline_duration == pytest.approx(1.0)
    plan = _plan([clip])
    assert plan.program_duration == pytest.approx(1.0)
    assert plan.track_clips(Track.V1) == [clip]
    with pytest.raises(ValidationError):
        PlanClip.model_validate({**clip.model_dump(), "shell_command": "rm -rf /"})
    with pytest.raises(ValidationError):
        PlanClip.model_validate({**clip.model_dump(), "speed": 0})
    roundtrip = EditPlan.model_validate_json(plan.model_dump_json())
    assert roundtrip == plan


def test_repository_roundtrip_filters_and_upsert(tmp_path: Path) -> None:
    repo = Repository(tmp_path / "db.sqlite")
    proj = Project(id=new_id("proj"), name="trip", content_tags=["travel"])
    repo.save(proj)
    asset = MediaAsset(
        id="asset_1", project_id=proj.id, path="/x/a.mp4", filename="a.mp4", size_bytes=1,
        mtime=0.0,
        analysis={"probe": StageResult(status=StageStatus.COMPLETE, method="ffprobe")},
    )
    repo.save(asset)
    assert repo.get(MediaAsset, "asset_1").analysis["probe"].status == StageStatus.COMPLETE
    asset.duration_seconds = 12.5
    repo.save(asset)  # upsert
    assert repo.count(MediaAsset) == 1
    assert repo.list(MediaAsset, project_id=proj.id)[0].duration_seconds == 12.5
    assert repo.list(MediaAsset, project_id="other") == []
    assert repo.list(MediaAsset, id=["asset_1", "nope"])[0].id == "asset_1"
    repo.save(EditExample(id="ex1", selected=False, provenance=Provenance.FEEDBACK))
    assert [e.id for e in repo.list(EditExample, selected=False)] == ["ex1"]
    assert repo.list(EditExample, selected=True) == []
    with pytest.raises(NotFoundError):
        repo.get(Project, "missing")
    with pytest.raises(ValueError):
        repo.list(MediaAsset, filename="a.mp4")  # not an indexed column
    repo.close()
    # Re-opening runs migrations idempotently and keeps data.
    repo2 = Repository(tmp_path / "db.sqlite")
    assert repo2.get(Project, proj.id).content_tags == ["travel"]
    repo2.save(CreatorProfile(id="prof_1", name="me"))
    assert repo2.get(CreatorProfile, "prof_1").version == 1
    repo2.close()


def test_transaction_rolls_back(tmp_path: Path) -> None:
    repo = Repository(tmp_path / "db.sqlite")
    with pytest.raises(RuntimeError), repo.transaction():
        repo.save(Project(id="p1", name="a"))
        raise RuntimeError("boom")
    assert repo.find(Project, "p1") is None
    repo.close()


def test_path_confinement(tmp_path: Path) -> None:
    root = tmp_path / "media"
    (root / "sub").mkdir(parents=True)
    assert ensure_within(root / "sub" / "a.mp4", [root]) == (root / "sub" / "a.mp4").resolve()
    with pytest.raises(PathNotAllowedError):
        ensure_within(root / ".." / "etc" / "passwd", [root])
    with pytest.raises(PathNotAllowedError):
        ensure_within("/etc/passwd", [root])
    with pytest.raises(PathNotAllowedError):
        ensure_within(root / "a.mp4", [])
