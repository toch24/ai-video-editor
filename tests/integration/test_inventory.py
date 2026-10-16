from __future__ import annotations

import shutil
from pathlib import Path

from ai_video_editor.domain.common import new_id
from ai_video_editor.domain.models import AssetStatus, MediaAsset, MediaRole, Project
from ai_video_editor.ingest.inventory import ingest_path
from tests.conftest import requires_ffmpeg
from tests.media_factory import make_tone, make_video

pytestmark = requires_ffmpeg


def _project(ws, root: Path) -> Project:
    proj = Project(id=new_id("proj"), name="p", media_roots=[str(root.resolve())])
    ws.repo.save(proj)
    return proj


def test_ingest_catalogs_media_and_reports_problems(ws, media_dir: Path) -> None:
    make_video(media_dir / "a.mp4", [("red", 1.0), ("blue", 1.0)],
               creation_time="2024-05-01T10:00:00Z", timecode="01:00:00:00")
    make_video(media_dir / "sub_b.mov", [("green", 1.5)], audio=None)
    (media_dir / "nested").mkdir()
    shutil.copy(media_dir / "a.mp4", media_dir / "nested" / "copy_of_a.mp4")
    make_tone(media_dir / "song.wav", 2.0)
    (media_dir / "broken.mp4").write_bytes(b"not a video at all")
    (media_dir / "notes.txt").write_text("hello")

    proj = _project(ws, media_dir)
    report = ingest_path(ws, proj, media_dir)

    assert len(report.added) == 4  # a, copy, sub_b, song
    assert [Path(p).name for p in report.unreadable] == ["broken.mp4"]
    assert [Path(p).name for p in report.duplicates] == ["copy_of_a.mp4"]
    assert [Path(p).name for p in report.skipped] == ["notes.txt"]

    by_name = {a.filename: a for a in ws.repo.list(MediaAsset, project_id=proj.id)}
    a = by_name["a.mp4"]
    assert a.status == AssetStatus.OK and a.has_video and a.has_audio
    assert a.duration_seconds is not None and abs(a.duration_seconds - 2.0) < 0.15
    assert (a.width, a.height) == (320, 180)
    assert a.fps is not None and abs(a.fps - 25) < 0.01
    assert a.creation_time is not None and a.creation_time.year == 2024
    assert a.start_timecode == "01:00:00:00"
    assert a.content_hash and a.hash_method
    assert by_name["copy_of_a.mp4"].status == AssetStatus.DUPLICATE
    assert by_name["copy_of_a.mp4"].duplicate_of == a.id
    assert by_name["sub_b.mov"].has_audio is False
    assert by_name["song.wav"].role == MediaRole.MUSIC and not by_name["song.wav"].has_video
    broken = by_name["broken.mp4"]
    assert broken.status == AssetStatus.UNREADABLE and broken.error_details

    # Idempotent re-run.
    again = ingest_path(ws, proj, media_dir)
    assert again.added == [] and again.updated == []
    assert len(again.unchanged) == 4
    assert len(ws.repo.list(MediaAsset, project_id=proj.id)) == 5

    # Removing and changing files is detected.
    (media_dir / "sub_b.mov").unlink()
    make_video(media_dir / "a.mp4", [("white", 3.0)])
    third = ingest_path(ws, proj, media_dir)
    assert [Path(p).name for p in third.missing] == ["sub_b.mov"]
    assert [Path(p).name for p in third.updated] == ["a.mp4"]
    refreshed = {a.filename: a for a in ws.repo.list(MediaAsset, project_id=proj.id)}
    assert refreshed["sub_b.mov"].status == AssetStatus.MISSING
    # The copy no longer matches the changed original, so neither is a duplicate now.
    assert refreshed["copy_of_a.mp4"].status == AssetStatus.OK
    assert refreshed["a.mp4"].duration_seconds is not None
    assert abs(refreshed["a.mp4"].duration_seconds - 3.0) < 0.15


def test_ingest_adds_folder_to_media_roots(ws, tmp_path: Path) -> None:
    folder = tmp_path / "elsewhere"
    folder.mkdir()
    make_video(folder / "x.mp4", [("red", 0.5)])
    proj = Project(id=new_id("proj"), name="q")
    ws.repo.save(proj)
    report = ingest_path(ws, proj, folder, role=MediaRole.REFERENCE_RENDER)
    assert report.warnings and "added media root" in report.warnings[0]
    stored = ws.repo.get(Project, proj.id)
    assert stored.media_roots == [str(folder.resolve())]
    assert ws.repo.list(MediaAsset, project_id=proj.id)[0].role == MediaRole.REFERENCE_RENDER
