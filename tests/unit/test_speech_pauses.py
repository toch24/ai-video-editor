"""Pause tightening for speech-driven edits: measurement, inference and planning."""

from __future__ import annotations

import itertools

import pytest

from ai_video_editor.analysis.speech_pauses import (
    SpeechTiming,
    silence_reliable,
    speech_timing,
    tighten,
)
from ai_video_editor.domain.common import Provenance, StageResult, StageStatus, new_id
from ai_video_editor.domain.models import (
    AudioFeatures,
    MediaAsset,
    Project,
    Transcript,
    TranscriptSegment,
    Word,
)
from ai_video_editor.domain.plan import EditPlan, Track
from ai_video_editor.domain.profile import Confidence, ProfileStatistics
from ai_video_editor.planning.context import DEFAULT_MAX_KEPT_PAUSE
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.service import make_plan
from ai_video_editor.planning.validation import validate_plan
from ai_video_editor.style.profile_builder import build_profile
from ai_video_editor.style.report import profile_report
from ai_video_editor.style.statistics import infer_max_kept_pause
from tests.builders import Builder
from tests.unit.test_profile import vlog_projects

# --------------------------------------------------------------------------- helpers

Seg = tuple[float, float, list[tuple[float, float, str]]]  # nominal start, end, words


def _segments(segs: list[Seg], *, with_words: bool) -> list[TranscriptSegment]:
    return [TranscriptSegment(start=a, end=b, text=" ".join(w for _, _, w in words),
                              words=[Word(start=s, end=e, text=w) for s, e, w in words]
                              if with_words else None)
            for a, b, words in segs]


def talking_asset(b: Builder, proj: Project, name: str, duration: float, segs: list[Seg], *,
                  with_words: bool = True, minutes: float = 0.0,
                  silences: list[tuple[float, float]] | None = None) -> MediaAsset:
    """A talking-head take whose transcript has word timings (or only segments)."""
    asset = b.asset(proj, name, duration, minutes=minutes)
    asset.analysis["transcript"] = StageResult(status=StageStatus.COMPLETE, method="test")
    b.repo.save(Transcript(id=new_id("tr"), media_asset_id=asset.id, provider="test",
                           segments=_segments(segs, with_words=with_words)))
    if silences is not None:
        asset.analysis["audio"] = StageResult(status=StageStatus.COMPLETE)
        b.repo.save(AudioFeatures(id=new_id("aud"), media_asset_id=asset.id,
                                  method="rms-stream-v1", duration_seconds=duration,
                                  hop_seconds=0.1, silence_ranges=silences))
    b.repo.save(asset)
    b.shots(asset, [0.0, duration], speech_ratio=0.9)
    return asset


def _w(a: float, b: float, text: str) -> tuple[float, float, str]:
    return a, b, text


# New footage: unit A has a 2.0 s pause hidden inside one transcript unit (segment
# timings are continuous, words show the pause), unit B a 0.5 s pause, unit C none.
NEW_TAKE: list[Seg] = [
    (1.0, 3.2, [_w(1.0, 1.5, "hello"), _w(1.6, 2.4, "everyone")]),
    (3.2, 6.0, [_w(4.4, 5.0, "today"), _w(5.1, 6.0, "markets")]),
    (8.0, 10.0, [_w(8.0, 9.0, "fresh"), _w(9.1, 10.0, "bread")]),
    (10.0, 12.0, [_w(10.5, 11.2, "and"), _w(11.3, 12.0, "cheese")]),
    (15.0, 18.0, [_w(15.0, 16.4, "see"), _w(16.5, 18.0, "you")]),
]
LONG_PAUSE = (2.4, 4.4)
SHORT_PAUSE = (10.0, 10.5)


def word_spans(segs: list[Seg]) -> list[tuple[float, float]]:
    return [(min(s for s, _, _ in w), max(e for _, e, _ in w)) for _, _, w in segs]


def new_talk_project(b: Builder, tags: list[str], *, broll: bool = True, **kwargs):
    proj = b.project(f"talk-{'-'.join(tags)}", tags)
    take = talking_asset(b, proj, "T001.mp4", 20.0, NEW_TAKE, **kwargs)
    if broll:
        cut = b.asset(proj, "street.mp4", 8.0, minutes=10, transcript=[])
        b.shots(cut, [0, 4, 8], speech_ratio=0.0)
    return proj, take


def tightening_note(plan: EditPlan) -> str:
    return next(n for n in plan.notes if "pause tightening" in n)


def assert_no_cut_inside_speech(plan: EditPlan, spans: list[tuple[float, float]]) -> None:
    for clip in plan.track_clips(Track.V1):
        for a, b in spans:
            assert not (a + 1e-6 < clip.source_start_seconds < b - 1e-6), (clip, a, b)
            assert not (a + 1e-6 < clip.source_end_seconds < b - 1e-6), (clip, a, b)


# --------------------------------------------------------------------------- units


def test_word_timings_reveal_pauses_inside_continuous_segments() -> None:
    tr = Transcript(id="tr_1", media_asset_id="a", provider="t",
                    segments=_segments(NEW_TAKE, with_words=True))
    timing = speech_timing(tr)
    assert timing.method == "words"
    pauses = [(round(p.start, 3), round(p.end, 3)) for p in timing.pauses()]
    assert LONG_PAUSE in pauses and SHORT_PAUSE in pauses
    # Without words, the continuous segment timings hide the long pause.
    plain = speech_timing(Transcript(id="tr_2", media_asset_id="a", provider="t",
                                     segments=_segments(NEW_TAKE, with_words=False)))
    assert plain.method == "segments"
    assert all(p.start != pytest.approx(2.4) for p in plain.pauses())


def test_pauses_treat_overlapping_spans_as_continuous_speech() -> None:
    timing = SpeechTiming([(0.0, 10.0), (5.0, 6.0), (8.0, 9.0), (9.5, 12.0), (13.0, 14.0)],
                          "segments")
    assert [(p.start, p.end) for p in timing.pauses(7.0, 20.0)] == [(12.0, 13.0)]


def test_tighten_splits_long_pauses_only_and_keeps_padding() -> None:
    timing = SpeechTiming([(1.0, 3.0), (5.0, 7.0), (7.5, 9.0)], "words")
    out = tighten(timing, 0.8, 9.3, max_kept=0.8, keep_pre=0.2, keep_post=0.3,
                  min_piece=0.5, fps=25.0)
    assert [(round(p.start, 3), round(p.end, 3)) for p in out.removed] == [(3.3, 4.8)]
    assert [(round(a, 3), round(b, 3)) for a, b in out.pieces] == [(0.8, 3.3), (4.8, 9.3)]
    # A pause no longer than the maximum is kept whole.
    assert tighten(timing, 0.8, 9.3, max_kept=2.0, keep_pre=0.2, keep_post=0.3,
                   min_piece=0.5).removed == []


def test_tighten_respects_min_piece_and_scales_padding_to_max_pause() -> None:
    timing = SpeechTiming([(1.0, 1.3), (3.0, 6.0), (9.0, 9.2)], "words")
    out = tighten(timing, 0.9, 9.4, max_kept=0.8, keep_pre=0.2, keep_post=0.3,
                  min_piece=1.0)
    # Both pieces at the edges would be shorter than 1 s: no cut at all.
    assert out.removed == [] and out.pieces == [(0.9, 9.4)]
    # Padding larger than the maximum kept pause shrinks to fit it.
    out = tighten(SpeechTiming([(0.0, 2.0), (5.0, 7.0)], "words"), 0.0, 7.0, max_kept=0.5,
                  keep_pre=0.5, keep_post=0.5, min_piece=0.5)
    (cut,) = out.removed
    assert (cut.start - 2.0) + (5.0 - cut.end) == pytest.approx(0.5)


def test_tighten_skips_cuts_shorter_than_a_frame() -> None:
    timing = SpeechTiming([(0.0, 2.0), (2.81, 5.0)], "words")
    out = tighten(timing, 0.0, 5.0, max_kept=0.8, keep_pre=0.4, keep_post=0.4,
                  min_piece=0.5, fps=25.0)
    assert out.removed == []  # 0.01 s rounds away on a 25 fps grid


def test_silence_trims_segment_edges_when_reliable() -> None:
    segs = _segments([(1.0, 4.0, [_w(1.0, 4.0, "a b")]), (4.0, 8.0, [_w(4.0, 8.0, "c d")]),
                      (8.0, 12.0, [_w(8.0, 12.0, "e f")])], with_words=False)
    tr = Transcript(id="tr_s", media_asset_id="a", provider="t", segments=segs)
    audio = AudioFeatures(id="aud_s", media_asset_id="a", method="rms", duration_seconds=12,
                          hop_seconds=0.1, silence_ranges=[(2.9, 4.6), (9.5, 10.2)])
    assert silence_reliable(tr, audio)
    timing = speech_timing(tr, audio)
    assert "silence" in timing.method
    # The silence across the 4.0 s boundary becomes a pause; the one in the middle of
    # the third segment is ignored (never cut inside a segment).
    assert [(p.start, p.end) for p in timing.pauses()] == [(2.9, 4.6)]
    # Silence over most of the speech is quiet speech, not pauses: ignored entirely.
    loud = audio.model_copy(update={"silence_ranges": [(1.0, 7.5)]})
    assert not silence_reliable(tr, loud)
    assert speech_timing(tr, loud).pauses() == []


def test_infer_max_kept_pause_separates_kept_from_removed() -> None:
    assert infer_max_kept_pause([], []) is None
    assert infer_max_kept_pause([0.3, 0.5, 0.9], [1.6, 2.0]) == (0.9, 0)
    value, errors = infer_max_kept_pause([0.3, 0.5, 1.8], [1.0, 1.2, 2.5])
    assert (value, errors) == (0.5, 1)
    value, errors = infer_max_kept_pause([], [1.5, 2.0])
    assert value == pytest.approx(1.5, abs=0.01) and value < 1.5 and errors == 0
    assert infer_max_kept_pause([0.4, 1.1], []) == (1.1, 0)


# --------------------------------------------------------------------------- profile

# Reference take: word spans with pauses 0.6, 1.4, 2.0, 0.5, 2.5 between them. Segment
# timings are continuous, so only the words show where the pauses are.
REF_WORDS = [(1.0, 3.0), (3.6, 6.0), (7.4, 9.0), (11.0, 13.0), (13.5, 15.0), (17.5, 19.0)]


def ref_take() -> list[Seg]:
    ends = [a for a, _ in REF_WORDS[1:]] + [19.0]  # each segment runs to the next one
    return [(a, ends[i], [_w(a, b, f"phrase{i}")]) for i, (a, b) in enumerate(REF_WORDS)]


def tightening_creator(b: Builder, n: int = 3) -> None:
    """Keeps pauses up to 1.4 s inside clips, cuts out 2.0 s and 2.5 s pauses."""
    for k in range(n):
        proj = b.project(f"talk-ref{k}", ["talk"])
        take = talking_asset(b, proj, "A001.mp4", 22.0, ref_take())
        b.timeline(proj, [
            {"asset": take, "src": 0.8, "dur": 8.5},  # keeps the 0.6 and 1.4 s pauses
            {"asset": take, "src": 10.8, "dur": 4.5},  # cut 9.3-10.8 out of a 2.0 s pause
            {"asset": take, "src": 17.3, "dur": 2.0},  # cut 15.3-17.3 out of a 2.5 s pause
        ], name=f"talk{k}")


def test_profile_measures_kept_and_removed_pauses(ws) -> None:
    b = Builder(ws.repo)
    tightening_creator(b)
    profile = build_profile(ws, "talker", scope_tags=["talk"])
    s = profile.statistics
    assert s.kept_pause is not None and s.removed_pause is not None
    assert s.kept_pause.distribution.n == 9
    assert sorted({round(x, 3) for x in (s.kept_pause.distribution.min,
                                          s.kept_pause.distribution.max)}) == [0.5, 1.4]
    assert s.removed_pause.distribution.n == 6
    assert s.removed_pause.distribution.min == pytest.approx(2.0)
    assert s.removed_pause.distribution.max == pytest.approx(2.5)
    assert s.max_kept_pause is not None
    assert s.max_kept_pause.value == pytest.approx(1.4)
    assert s.max_kept_pause.provenance == Provenance.TIMELINE
    assert s.max_kept_pause.sources == 3
    assert s.max_kept_pause.confidence == Confidence.MEDIUM  # three timelines cap it
    assert "words" in (s.max_kept_pause.note or "")
    report = profile_report(profile)
    assert "Pauses kept inside speech" in report
    assert "Pauses cut out (jump cut)" in report
    assert "| Longest kept pause | 1.40s" in report


def test_profile_without_pause_data_leaves_pause_stats_empty(ws) -> None:
    b = Builder(ws.repo)
    vlog_projects(b)  # one sentence per clip; jump cuts skip speech, not pauses
    s = build_profile(ws, "me-vlog", scope_tags=["vlog"]).statistics
    assert s.kept_pause is None and s.removed_pause is None and s.max_kept_pause is None
    assert ProfileStatistics.model_validate(s.model_dump()) == s


# --------------------------------------------------------------------------- planning


def test_planner_cuts_long_pause_keeps_short_one_with_labelled_default(ws) -> None:
    b = Builder(ws.repo)
    proj, take = new_talk_project(b, ["vlog"])
    result = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=11.5,
                                       use_profile=False))
    plan = result.plan
    assert result.validation.ok
    v1 = plan.track_clips(Track.V1)
    assert all(c.media_asset_id == take.id for c in v1)
    spans = word_spans(NEW_TAKE)
    assert_no_cut_inside_speech(plan, spans)
    ranges = [(c.source_start_seconds, c.source_end_seconds) for c in v1]
    # The 2.0 s pause is cut out, leaving the default padding on either side.
    removed = [(a_end, b_start) for (_, a_end), (b_start, _) in itertools.pairwise(ranges)
               if LONG_PAUSE[0] <= a_end and b_start <= LONG_PAUSE[1]]
    assert len(removed) == 1
    a_end, b_start = removed[0]
    assert a_end == pytest.approx(LONG_PAUSE[0] + 0.25)
    assert b_start == pytest.approx(LONG_PAUSE[1] - 0.12)
    # The 0.5 s pause stays inside one clip.
    assert any(a < SHORT_PAUSE[0] and SHORT_PAUSE[1] < b for a, b in ranges)
    # Duration accounting: V1 clips butt together and land on the target.
    assert plan.program_duration == pytest.approx(sum(c.timeline_duration for c in v1))
    assert abs(plan.program_duration - 11.5) <= plan.duration_tolerance_seconds
    note = tightening_note(plan)
    assert "removed 1 pause(s) totalling 1.6s" in note
    assert f"max kept pause {DEFAULT_MAX_KEPT_PAUSE:.2f}s [default]" in note
    assert "speech timing from words" in note
    assert any(n.startswith("max kept pause: 0.80s [default]") for n in plan.notes)
    # The new jump cut inside the take is covered by a cutaway.
    cut_at = next(c.timeline_end_seconds for c in v1
                  if c.source_end_seconds == pytest.approx(LONG_PAUSE[0] + 0.25))
    assert any(o.timeline_start_seconds < cut_at < o.timeline_end_seconds
               for o in plan.track_clips(Track.V2))
    assert validate_plan(ws, plan).ok


def test_planner_uses_the_creators_max_pause(ws) -> None:
    b = Builder(ws.repo)
    tightening_creator(b)
    build_profile(ws, "talker", scope_tags=["talk"])
    # A 1.2 s pause: longer than the 0.8 s default, shorter than this creator's 1.4 s.
    segs: list[Seg] = [(1.0, 3.0, [_w(1.0, 3.0, "one two")]),
                       (3.0, 6.0, [_w(4.2, 6.0, "three four")]),
                       (9.0, 12.0, [_w(9.0, 12.0, "five six")])]
    proj = b.project("talk-new", ["talk"])
    take = talking_asset(b, proj, "N001.mp4", 14.0, segs)
    with_profile = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=9.0,
                                             use_music=False)).plan
    note = tightening_note(with_profile)
    assert "removed 0 pause(s)" in note and "max kept pause 1.40s [profile]" in note
    assert any(c.source_start_seconds < 3.0 and c.source_end_seconds > 4.2
               for c in with_profile.track_clips(Track.V1))
    without = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=8.0,
                                        use_profile=False)).plan
    assert "removed 1 pause(s)" in tightening_note(without)
    assert "[default]" in tightening_note(without)
    assert_no_cut_inside_speech(without, word_spans(segs))
    assert all(c.media_asset_id == take.id for c in without.track_clips(Track.V1))


def test_explicit_max_pause_preference_overrides_profile(ws) -> None:
    b = Builder(ws.repo)
    tightening_creator(b)
    profile = build_profile(ws, "talker", scope_tags=["talk"])
    profile.explicit_preferences.max_pause_seconds = 3.0
    ws.repo.save(profile)
    proj, _ = new_talk_project(b, ["talk"], broll=False)
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=12.0)).plan
    assert "removed 0 pause(s)" in tightening_note(plan)
    assert "max kept pause 3.00s [explicit preference]" in tightening_note(plan)


def test_tightening_is_content_agnostic(ws) -> None:
    b = Builder(ws.repo)
    plans = []
    for tags in (["vlog"], ["interview"], ["feature-film"]):
        proj, _ = new_talk_project(b, tags, broll=False)
        plans.append(make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=11.5,
                                               use_profile=False)).plan)
    shapes = [[(round(c.source_start_seconds, 3), round(c.source_end_seconds, 3))
               for c in p.track_clips(Track.V1)] for p in plans]
    assert shapes[0] == shapes[1] == shapes[2]
    assert len(shapes[0]) == 4  # three units, one of them split at its long pause


def test_silence_ranges_tighten_when_there_are_no_word_timings(ws) -> None:
    b = Builder(ws.repo)
    # Subtitle-style timings: continuous segments; the audio shows a 1.6 s silence
    # across the boundary between the first two.
    segs: list[Seg] = [(1.0, 4.0, [_w(1.0, 4.0, "first line here")]),
                       (4.0, 7.0, [_w(4.0, 7.0, "second line there")]),
                       (9.0, 12.0, [_w(9.0, 12.0, "third line too")])]
    proj = b.project("srt-talk", ["tutorial"])
    take = talking_asset(b, proj, "S001.mp4", 14.0, segs, with_words=False,
                         silences=[(3.0, 4.6)])
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=8.5,
                                     use_profile=False)).plan
    note = tightening_note(plan)
    assert "removed 1 pause(s)" in note and "speech timing from silence" in note
    ends = [c.source_end_seconds for c in plan.track_clips(Track.V1)]
    assert any(e == pytest.approx(3.0 + 0.25) for e in ends)
    assert_no_cut_inside_speech(plan, [(1.0, 3.0), (4.6, 7.0), (9.0, 12.0)])
    # Unreliable silence (most of the speech marked silent) is ignored.
    proj2 = b.project("srt-quiet", ["tutorial"])
    talking_asset(b, proj2, "S002.mp4", 14.0, segs, with_words=False,
                  silences=[(1.0, 7.5)])
    plan2 = make_plan(ws, PlanRequest(project_id=proj2.id, target_duration_seconds=8.5,
                                      use_profile=False)).plan
    assert "removed 0 pause(s)" in tightening_note(plan2)
    assert "silence" not in tightening_note(plan2)
    assert all(c.media_asset_id != take.id for c in plan2.track_clips(Track.V1))


def test_script_assembly_tightens_long_pauses_in_takes(ws, tmp_path) -> None:
    b = Builder(ws.repo)
    proj = b.project("scene", ["film"])
    line = "Nobody goes to the lighthouse anymore because of the storm."
    words = line.split()
    segs: list[Seg] = [(0.5, 2.0, [_w(0.5 + 0.15 * i, 0.6 + 0.15 * i, w)
                                   for i, w in enumerate(words[:5])]),
                       (2.0, 5.0, [_w(3.5 + 0.15 * i, 3.6 + 0.15 * i, w)
                                   for i, w in enumerate(words[5:])])]
    talking_asset(b, proj, "sc1_t1.mov", 6.0, segs)
    script = tmp_path / "scene.txt"
    script.write_text("Where were you last night?\n" + line + "\nI was at the harbour.\n",
                      encoding="utf-8")
    plan = make_plan(ws, PlanRequest(project_id=proj.id, script_path=str(script),
                                     target_duration_seconds=4.0, use_profile=False)).plan
    v1 = plan.track_clips(Track.V1)
    assert len(v1) == 2 and "removed 1 pause(s)" in tightening_note(plan)
    assert_no_cut_inside_speech(plan, word_spans(segs))


def test_tightened_selection_still_lands_on_the_target(ws) -> None:
    """Budgets count tightened lengths, so cutting pauses neither undershoots the target
    nor makes the planner think the material ran out."""
    b = Builder(ws.repo)
    proj = b.project("long-talk", ["podcast"])
    segs: list[Seg] = []
    for i in range(10):  # each unit: 2 s of speech, a 1.5 s pause, 2 s of speech
        t0 = 1.0 + 8.0 * i
        segs.append((t0, t0 + 2.5, [_w(t0, t0 + 2.0, f"topic{i} starts")]))
        segs.append((t0 + 2.5, t0 + 5.5, [_w(t0 + 3.5, t0 + 5.5, f"topic{i} ends")]))
    talking_asset(b, proj, "P001.mp4", 82.0, segs)
    # Four whole units come to 4 x (5.5 - 1.13 cut + 0.37 padding) = 18.96 s.
    plan = make_plan(ws, PlanRequest(project_id=proj.id, target_duration_seconds=19.0,
                                     use_profile=False)).plan
    v1 = plan.track_clips(Track.V1)
    assert abs(plan.program_duration - 19.0) <= plan.duration_tolerance_seconds
    assert plan.program_duration == pytest.approx(sum(c.timeline_duration for c in v1))
    assert not any("target reduced" in w for w in plan.warnings)
    note = tightening_note(plan)
    n_cut = int(note.split("removed ")[1].split(" pause")[0])
    assert n_cut >= 3
    assert_no_cut_inside_speech(plan, word_spans(segs))
    assert all(c.timeline_duration >= 0.5 for c in v1)  # min clip length kept
