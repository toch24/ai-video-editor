from __future__ import annotations

import pytest

from ai_video_editor.domain.common import Provenance
from ai_video_editor.domain.models import EditExample, MediaRole, TrackKind
from ai_video_editor.domain.profile import Confidence, EditDriver, Ordering
from ai_video_editor.style.profile_builder import build_profile, latest_profile, resolve_profile
from ai_video_editor.style.report import profile_report
from ai_video_editor.style.statistics import kendall_tau
from tests.builders import Builder

BEATS = [round(0.5 * i, 3) for i in range(0, 120)]  # 120 BPM grid


def montage_projects(b: Builder, n: int = 3, *, tags=("travel",)) -> None:
    """Beat-cut montages from chronologically shot clips, with a music bed."""
    for k in range(n):
        proj = b.project(f"trip{k}", list(tags))
        clips = [b.asset(proj, f"C{i:04d}.mp4", 10.0, minutes=i) for i in range(6)]
        song = b.asset(proj, "song.mp3", 60.0, role=MediaRole.MUSIC, beats=BEATS)
        for c in clips:
            b.shots(c, [0, 5, 10], motion=0.05)
        durs = [2.0, 1.5, 2.0, 1.0, 2.5, 3.0]
        timeline = [{"asset": c, "src": 1.0 + 0.5 * k, "dur": d} for c, d in zip(clips, durs,
                                                                                    strict=True)]
        timeline.append({"asset": song, "src": 0.0, "dur": sum(durs), "kind": TrackKind.AUDIO,
                         "at": 0.0})
        b.timeline(proj, timeline, name=f"montage{k}")


def vlog_projects(b: Builder, n: int = 3) -> None:
    """Speech-driven edits: jump cuts in one talking-head take plus b-roll cutaways."""
    for k in range(n):
        proj = b.project(f"vlog{k}", ["vlog"])
        speech = [(1.0 + 4 * i, 3.6 + 4 * i, f"sentence {i}") for i in range(10)]
        talk = b.asset(proj, "A001.mp4", 40.0, minutes=0, transcript=speech)
        broll = b.asset(proj, "B001.mp4", 20.0, minutes=5, transcript=[])
        b.shots(talk, [0, 20, 40], speech_ratio=0.65)
        b.shots(broll, [0, 10, 20], speech_ratio=0.0)
        clips = []
        for i in range(0, 10, 2):
            # Cut 0.2 s before speech and 0.3 s after: tight but not mid-word.
            clips.append({"asset": talk, "src": 1.0 + 4 * i - 0.2, "dur": 2.6 + 0.5})
        clips.append({"asset": broll, "src": 2.0, "dur": 2.0, "track": 2, "at": 1.0})
        clips.append({"asset": broll, "src": 12.0, "dur": 3.0, "track": 2, "at": 8.0})
        b.timeline(proj, clips, name=f"vlog{k}")


def test_music_driven_profile(ws) -> None:
    b = Builder(ws.repo)
    montage_projects(b)
    profile = build_profile(ws, "me", scope_tags=["travel"])
    s = profile.statistics
    assert s.timelines_analyzed == 3
    assert s.shot_duration is not None
    assert s.shot_duration.distribution.n == 18
    assert s.shot_duration.distribution.median == pytest.approx(2.0)
    assert s.shot_duration.provenance == Provenance.TIMELINE
    assert s.shot_duration.confidence == Confidence.MEDIUM  # 3 timelines caps confidence
    assert s.music_presence is not None and s.music_presence.value == 1.0
    assert s.beat_alignment is not None
    assert s.beat_alignment.aligned_fraction == 1.0
    assert s.beat_alignment.lift > 2
    assert s.beats_per_shot is not None and s.beats_per_shot.distribution.median == 4.0
    assert s.chronology is not None and s.chronology.value == pytest.approx(1.0)
    assert s.inferred_driver == EditDriver.MUSIC
    assert s.inferred_ordering == Ordering.CHRONOLOGICAL
    assert s.transition_rates["cut"].value == 1.0
    assert s.speech_coverage is None  # never transcribed: unknown, not zero
    assert any("speech coverage unknown" in w for w in profile.warnings)
    report = profile_report(profile)
    assert "music" in report and "Shot duration (V1)" in report


def test_speech_driven_profile_and_scoping(ws) -> None:
    b = Builder(ws.repo)
    montage_projects(b, n=2)
    vlog_projects(b, n=3)
    profile = build_profile(ws, "me-vlog", scope_tags=["vlog"])
    s = profile.statistics
    assert s.timelines_analyzed == 3  # travel projects are out of scope
    assert s.inferred_driver == EditDriver.SPEECH
    assert s.speech_coverage is not None and s.speech_coverage.value > 0.75
    assert s.jump_cut_rate is not None and s.jump_cut_rate.value == pytest.approx(1.0)
    assert s.overlay_duration is not None
    assert s.overlay_duration.distribution.median == pytest.approx(2.5)
    assert s.overlays_per_minute is not None and s.overlays_per_minute.value > 5
    assert s.speech_padding_pre is not None
    assert s.speech_padding_pre.distribution.median == pytest.approx(0.2)
    assert s.speech_padding_post is not None
    assert s.speech_padding_post.distribution.median == pytest.approx(0.3)
    assert s.music_presence is not None and s.music_presence.value == 0.0

    examples = ws.repo.list(EditExample)
    assert {e.category for e in examples} == {"speech", "overlay"}
    speech_examples = [e for e in examples if e.category == "speech"]
    assert all(e.speech_aligned for e in speech_examples)
    assert all(e.content_tags == ["vlog"] for e in examples)


def test_no_data_profile_is_explicit_about_it(ws) -> None:
    profile = build_profile(ws, "empty")
    assert profile.statistics.timelines_analyzed == 0
    assert profile.statistics.shot_duration is None
    assert profile.statistics.inferred_driver is None
    assert any("no reference timelines" in w for w in profile.warnings)


def test_rendered_only_profile_is_labelled(ws) -> None:
    b = Builder(ws.repo)
    proj = b.project("renders", ["film"])
    render = b.asset(proj, "final.mp4", 12.0, role=MediaRole.REFERENCE_RENDER)
    b.timeline(proj, [{"asset": render, "src": t, "dur": 3.0} for t in (0, 3, 6, 9)],
               provenance=Provenance.RENDERED_OUTPUT, render_asset_id=render.id)
    profile = build_profile(ws, "film")
    s = profile.statistics
    assert s.timelines_analyzed == 0 and s.rendered_references_analyzed == 1
    assert s.shot_duration is not None
    assert s.shot_duration.provenance == Provenance.RENDERED_OUTPUT
    assert s.chronology is None and s.jump_cut_rate is None  # not knowable from a render
    assert any("rendered videos only" in w for w in profile.warnings)
    assert ws.repo.list(EditExample) == []


def test_unmapped_clips_warn_and_negatives_need_complete_footage(ws) -> None:
    b = Builder(ws.repo)
    proj = b.project("complete", ["travel"], footage_complete=True)
    used = b.asset(proj, "used.mp4", 10.0)
    unused = b.asset(proj, "unused.mp4", 10.0, minutes=3)
    b.shots(used, [0, 5, 10])
    b.shots(unused, [0, 5, 10])
    b.timeline(proj, [
        {"asset": used, "src": 0.5, "dur": 2.0},
        {"asset": None, "src": 0.0, "dur": 2.0},
        {"asset": None, "src": 0.0, "dur": 2.0},
    ])
    profile = build_profile(ws, "x")
    assert any("not mapped" in w for w in profile.warnings)
    negatives = ws.repo.list(EditExample, selected=False)
    assert {e.shot_id for e in negatives} == {
        f"shot_{used.id}_1", f"shot_{unused.id}_0", f"shot_{unused.id}_1"}
    assert profile.statistics.source_selectivity is not None
    assert profile.statistics.source_selectivity.value == pytest.approx(0.1)


def test_profile_versions_are_kept(ws) -> None:
    b = Builder(ws.repo)
    montage_projects(b, n=1)
    first = build_profile(ws, "me")
    second = build_profile(ws, "me")
    assert (first.version, second.version) == (1, 2)
    assert second.parent_profile_id == first.id
    assert latest_profile(ws, "me") == second
    assert resolve_profile(ws, first.id) == first
    # Rebuilding examples is idempotent.
    assert len(ws.repo.list(EditExample)) == 6


def test_kendall_tau() -> None:
    assert kendall_tau([1, 2, 3, 4], [1, 2, 3, 4]) == 1.0
    assert kendall_tau([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert kendall_tau([1, 2], [1, 2]) is None
