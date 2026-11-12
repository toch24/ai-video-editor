"""Regression tests for review findings in retrieval, planning context and profile building."""

from __future__ import annotations

import math
import time
import tracemalloc

import numpy as np
import pytest
from pydantic import ValidationError

from ai_video_editor.domain.common import Provenance, new_id
from ai_video_editor.domain.models import (
    EditExample,
    FeedbackEvent,
    FeedbackType,
    MediaRole,
    ReferenceTimeline,
    TrackKind,
)
from ai_video_editor.domain.plan import EditPlan, OutputSettings, PlanClip
from ai_video_editor.feedback.corrections import TrimOp, apply_corrections
from ai_video_editor.feedback.preferences import update_profile_from_feedback
from ai_video_editor.planning.context import (
    REJECTED_PENALTY,
    PlanningContext,
    penalise_rejected,
)
from ai_video_editor.planning.request import PlanRequest
from ai_video_editor.planning.validation import validate_plan
from ai_video_editor.retrieval.candidates import Candidate, CandidatePool, Ranker
from ai_video_editor.style.examples import build_examples
from ai_video_editor.style.features import FEATURE_NAMES
from ai_video_editor.style.profile_builder import build_profile
from ai_video_editor.style.statistics import compute_statistics, kendall_tau, load_context
from tests.builders import Builder
from tests.unit.test_corrections import make_plan_fixture

NAN, INF = float("nan"), float("inf")


# ------------------------------------------------------------------ non-finite numbers


def test_plan_schema_rejects_non_finite_numbers() -> None:
    base = {"id": "c1", "media_asset_id": "a", "source_start_seconds": 0.0,
            "source_end_seconds": 2.0, "timeline_start_seconds": 0.0}
    for key in ("source_start_seconds", "source_end_seconds", "timeline_start_seconds",
                "gain_db"):
        for bad in (NAN, INF):
            with pytest.raises(ValidationError):
                PlanClip.model_validate(base | {key: bad})
    clip = PlanClip.model_validate(base)
    with pytest.raises(ValidationError):
        clip.gain_db = NAN  # validate_assignment must apply the same rule
    with pytest.raises(ValidationError):
        OutputSettings(fps=INF)
    with pytest.raises(ValidationError):
        PlanRequest(project_id="p", fps=NAN)
    # A hand-edited plan file with a bare NaN token is refused on load.
    with pytest.raises(ValidationError):
        PlanClip.model_validate_json(
            '{"id": "c1", "media_asset_id": "a", "source_start_seconds": NaN, '
            '"source_end_seconds": 2.0, "timeline_start_seconds": 0.0}')


def test_validate_plan_reports_non_finite_values_that_bypassed_the_schema(ws) -> None:
    fx = make_plan_fixture(ws)
    clips = list(fx.plan.clips)
    # model_copy(update=...) skips validation, so validate_plan must not trust the schema.
    clips[2] = clips[2].model_copy(update={"source_end_seconds": NAN})
    clips[4] = clips[4].model_copy(update={"gain_db": INF})
    bad = fx.plan.model_copy(update={
        "clips": clips, "output": fx.plan.output.model_copy(update={"fps": NAN})})
    report = validate_plan(ws, bad)
    assert not report.ok
    assert any("c003" in e and "finite" in e for e in report.errors)
    assert any("c005" in e and "finite" in e for e in report.errors)
    assert any("output" in e and "finite" in e for e in report.errors)


# ------------------------------------------------------------------ ranker memory


def _reference_preference(ranker: Ranker, cands: list[Candidate]
                          ) -> tuple[np.ndarray, list[list[str]]]:
    """The original dense implementation, kept here as the behavioural oracle."""
    from ai_video_editor.retrieval.candidates import similarity_matrix

    def sims(examples: list[EditExample]) -> np.ndarray:
        s = similarity_matrix([c.features for c in cands], [e.features for e in examples])
        for j, e in enumerate(examples):
            emb = ranker._example_embeddings.get(e.shot_id or "")
            if emb is None:
                continue
            for i, c in enumerate(cands):
                if c.embedding is not None:
                    s[i, j] = 0.5 * s[i, j] + 0.5 * (float(np.dot(c.embedding, emb)) + 1) / 2
        for j, e in enumerate(examples):
            for i, c in enumerate(cands):
                if (c.kind == "speech") != (e.category == "speech"):
                    s[i, j] *= 0.5
        return s

    pos = sims(ranker.positives)
    k = min(ranker.k, pos.shape[1])
    top_idx = np.argsort(-pos, axis=1)[:, :k]
    pos_score = np.take_along_axis(pos, top_idx, axis=1).mean(axis=1)
    evidence = [[ranker.positives[j].id for j in row[:3]] for row in top_idx]
    if ranker.negatives:
        neg = sims(ranker.negatives)
        kn = min(ranker.k, neg.shape[1])
        neg_score = -np.sort(-neg, axis=1)[:, :kn].mean(axis=1)
        return np.clip(0.5 + (pos_score - neg_score), 0.0, 1.0), evidence
    return pos_score, evidence


def _random_setup(ws, n_cand: int, n_pos: int, n_neg: int, seed: int = 0, *,
                  embeddings: bool = True) -> tuple[Ranker, list[Candidate]]:
    rng = np.random.default_rng(seed)
    dim = 8

    def unit() -> np.ndarray:
        v = rng.normal(size=dim)
        return v / np.linalg.norm(v)

    def feats() -> dict[str, float]:
        # Some features missing, as for shots without quality analysis.
        return {k: float(rng.normal()) for k in FEATURE_NAMES if rng.uniform() > 0.15}

    cands = [Candidate(id=f"c{i}", kind="speech" if i % 3 == 0 else "visual",
                       media_asset_id="a", filename="a.mp4", shot_id=None, source_start=0.0,
                       source_end=1.0, order_key=(0.0, "a", float(i)), features=feats(),
                       embedding=unit() if embeddings and i % 2 else None)
             for i in range(n_cand)]
    examples = [EditExample(id=f"e{j}", selected=j < n_pos, shot_id=f"s{j}",
                            category="speech" if j % 4 == 0 else "visual", features=feats(),
                            provenance=Provenance.TIMELINE)
                for j in range(n_pos + n_neg)]
    ranker = Ranker(ws, CandidatePool.__new__(CandidatePool), examples=examples)
    if embeddings:
        ranker._example_embeddings = {f"s{j}": unit() for j in range(0, n_pos + n_neg, 3)}
    return ranker, cands


def test_chunked_preference_matches_dense_reference(ws) -> None:
    ranker, cands = _random_setup(ws, 700, 260, 190)
    pref, evidence = ranker._preference(cands)
    ref_pref, ref_evidence = _reference_preference(ranker, cands)
    np.testing.assert_allclose(pref, ref_pref, rtol=0, atol=1e-12)
    assert evidence == ref_evidence
    # Positives only (no negatives) follows the same path.
    ranker.negatives = []
    pref, evidence = ranker._preference(cands)
    ref_pref, ref_evidence = _reference_preference(ranker, cands)
    np.testing.assert_allclose(pref, ref_pref, rtol=0, atol=1e-12)
    assert evidence == ref_evidence


def test_preference_memory_and_time_are_bounded_at_scale(ws) -> None:
    ranker, cands = _random_setup(ws, 3000, 1000, 1000, seed=1)
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        pref, _ = ranker._preference(cands)
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert pref.shape == (3000,) and np.isfinite(pref).all()
    # The dense version peaks above 1 GB and spends ~20 s in Python double loops.
    assert peak < 120 * 2**20, f"peak {peak / 2**20:.0f} MiB"
    assert elapsed < 8.0, f"{elapsed:.1f}s"


# ------------------------------------------------------------------ speech example features


def test_speech_examples_use_the_used_range_duration_like_speech_candidates(ws) -> None:
    b = Builder(ws.repo)
    proj = b.project("interview", ["talk"], footage_complete=True)
    sentences = [(10.0 * i + 1.0, 10.0 * i + 8.0, f"line {i}") for i in range(120)]
    take = b.asset(proj, "take.mp4", 1200.0, transcript=sentences)
    b.shots(take, [0, 1200], speech_ratio=0.8)
    spare = b.asset(proj, "spare.mp4", 900.0, minutes=30, transcript=[(1.0, 899.0, "talk")])
    b.shots(spare, [0, 900], speech_ratio=0.9)
    tl = b.timeline(proj, [{"asset": take, "src": 10.0 * i + 0.8, "dur": 7.4}
                           for i in (0, 3, 7, 12)])
    examples = build_examples(load_context(ws, tl))
    speech = [e for e in examples if e.selected and e.category == "speech"]
    assert len(speech) == 4
    for e in speech:
        assert e.features["log_duration"] == pytest.approx(math.log(7.4))
    # Speech candidates are at most a few sentences long, never the whole take, so a
    # speech negative must not carry the 15-minute shot length either.
    neg = [e for e in examples if not e.selected and e.category == "speech"]
    assert neg and all(e.features["log_duration"] <= math.log(15.0) + 1e-9 for e in neg)
    pool = CandidatePool(ws, proj)
    cand = next(c for c in pool.candidates if c.kind == "speech")
    assert abs(cand.features["log_duration"] - speech[0].features["log_duration"]) < 0.1


# ------------------------------------------------------------------ rejection penalty


def _cand(cid: str, asset_id: str, start: float, end: float, kind: str = "visual") -> Candidate:
    return Candidate(id=cid, kind=kind, media_asset_id=asset_id, filename="x.mp4",
                     shot_id=None, source_start=start, source_end=end,
                     order_key=(0.0, "x", start), score=1.0)


def _reject(ws, plan: EditPlan, asset_id: str, start: float, end: float,
            candidate_id: str | None) -> None:
    ws.repo.save(FeedbackEvent(
        id=new_id("fb"), edit_plan_id=plan.id, event_type=FeedbackType.REJECT, clip_id="c003",
        original_decision={"media_asset_id": asset_id, "candidate_id": candidate_id,
                           "source_start_seconds": start, "source_end_seconds": end}))


def test_rejection_matches_material_not_a_reused_candidate_id(ws) -> None:
    fx = make_plan_fixture(ws)
    asset = fx.assets["C"].id
    # The user rejected sentence 1 (2-4 s). After re-transcription the ids shifted:
    # "sp_x_0001" now names a different sentence (6-8 s), and the rejected one is "sp_x_0000".
    _reject(ws, fx.plan, asset, 2.0, 4.0, "sp_x_0001")
    renumbered = _cand("sp_x_0001", asset, 6.0, 8.0, "speech")
    rejected_now = _cand("sp_x_0000", asset, 2.0, 4.0, "speech")
    ranked = [renumbered, rejected_now]
    assert penalise_rejected(ws, fx.project, ranked) == 1
    assert renumbered.score == 1.0
    assert rejected_now.score == pytest.approx(REJECTED_PENALTY)


def test_rejecting_a_window_of_a_long_take_avoids_that_window_only(ws) -> None:
    fx = make_plan_fixture(ws)
    asset = fx.assets["C"].id
    _reject(ws, fx.plan, asset, 100.0, 103.0, "vi_long")
    long_take = _cand("vi_long", asset, 0.0, 240.0)
    short = _cand("vi_short", fx.assets["D"].id, 0.0, 6.0)
    _reject(ws, fx.plan, fx.assets["D"].id, 1.0, 3.0, "vi_short")
    ranked = [long_take, short]
    penalise_rejected(ws, fx.project, ranked)
    # A typical shot is mostly the rejected material: penalised as before.
    assert short.score == pytest.approx(REJECTED_PENALTY)
    # Four minutes of other material stay usable...
    assert long_take.score == 1.0
    # ...but the rejected window itself is not picked again, even when the in-point
    # prior points straight at it.
    pool = CandidatePool(ws, fx.project)
    start, end = pool.best_window(long_take, 3.0, offset_prior=100.0 / 237.0)
    assert min(end, 103.0) - max(start, 100.0) <= 0.05


# ------------------------------------------------------------------ eval leakage


def test_excluded_project_feedback_neither_penalises_nor_ranks(ws) -> None:
    v1 = build_profile(ws, "me")
    fx = make_plan_fixture(ws, profile_id=v1.id)
    apply_corrections(ws, fx.plan, [TrimOp(op="trim", clip_id="c003", source_end=1.0)])
    _reject(ws, fx.plan, fx.assets["C"].id, 0.0, 2.0, None)
    v2 = update_profile_from_feedback(ws, "me")
    request = PlanRequest(project_id=fx.project.id, profile_id=v2.id, music_asset_ids=[])
    on = PlanningContext.build(ws, request)
    assert any(e.provenance == Provenance.FEEDBACK for e in on.examples)
    assert any("rejected in an earlier revision" in n for n in on.notes)

    held_out = PlanningContext.build(ws, request.model_copy(update={
        "feedback_exclude_project_ids": [fx.project.id]}))
    assert not any(e.provenance == Provenance.FEEDBACK for e in held_out.examples)
    assert not any("rejected in an earlier revision" in n for n in held_out.notes)
    assert not any("earlier revision" in c.explanation for c in held_out.ranked)
    # Excluding some other project changes nothing.
    other = PlanningContext.build(ws, request.model_copy(update={
        "feedback_exclude_project_ids": ["proj_other"]}))
    assert len(other.examples) == len(on.examples)
    assert [c.score for c in other.ranked] == [c.score for c in on.ranked]


# ------------------------------------------------------------------ example ids


def test_rebuilding_a_profile_keeps_example_ids(ws) -> None:
    b = Builder(ws.repo)
    proj = b.project("complete", ["travel"], footage_complete=True)
    used = b.asset(proj, "used.mp4", 10.0)
    unused = b.asset(proj, "unused.mp4", 10.0, minutes=3)
    b.shots(used, [0, 5, 10])
    b.shots(unused, [0, 5, 10])
    b.timeline(proj, [{"asset": used, "src": 0.5, "dur": 2.0},
                      {"asset": used, "src": 6.0, "dur": 2.0}])
    build_profile(ws, "x")
    first = sorted(e.id for e in ws.repo.list(EditExample))
    build_profile(ws, "x")
    second = sorted(e.id for e in ws.repo.list(EditExample))
    assert first == second
    assert len(first) == 4 and any(not e.selected for e in ws.repo.list(EditExample))


# ------------------------------------------------------------------ profile build scale


def test_build_examples_is_not_quadratic_in_decisions(ws) -> None:
    b = Builder(ws.repo)
    proj = b.project("long", ["doc"])
    asset = b.asset(proj, "roll.mp4", 9000.0)
    b.shots(asset, [30.0 * i for i in range(301)])
    tl = b.timeline(proj, [{"asset": asset, "src": 3.0 * i, "dur": 2.0} for i in range(3000)])
    ctx = load_context(ws, tl)
    t0 = time.perf_counter()
    examples = build_examples(ctx)
    elapsed = time.perf_counter() - t0
    assert len(examples) == 3000
    assert examples[1].previous_category == "visual" and examples[0].previous_category is None
    assert elapsed < 4.0, f"{elapsed:.1f}s"  # the list.index version takes ~15 s


def _brute_tau(a: list[float], b: list[float]) -> float | None:
    conc = disc = 0
    for i in range(len(a)):
        for j in range(i + 1, len(a)):
            s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
            conc += s > 0
            disc += s < 0
    return (conc - disc) / (conc + disc) if conc + disc else None


def test_kendall_tau_matches_brute_force_and_uses_little_memory() -> None:
    rng = np.random.default_rng(3)
    for n in (3, 7, 40):
        a = list(rng.integers(0, 6, n).astype(float))  # ties on both sides
        b = list(rng.integers(0, 6, n).astype(float))
        assert kendall_tau(a, b) == pytest.approx(_brute_tau(a, b))
    assert kendall_tau([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]) is None
    n = 4000
    order = list(range(n))
    tracemalloc.start()
    try:
        tau = kendall_tau([float(x) for x in order], [float(x) for x in order[::-1]])
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert tau == pytest.approx(-1.0)
    assert peak < 20 * 2**20, f"peak {peak / 2**20:.0f} MiB"  # n x n matrices: ~380 MiB


def test_beat_statistics_on_a_long_music_bed_use_little_memory(ws) -> None:
    b = Builder(ws.repo)
    proj = b.project("set", ["music"])
    clip = b.asset(proj, "C.mp4", 7200.0)
    b.shots(clip, [0, 3600, 7200])
    song = b.asset(proj, "mix.wav", 7200.0, role=MediaRole.MUSIC,
                   beats=[0.5 * i for i in range(14400)])
    clips = [{"asset": clip, "src": 2.0 * i, "dur": 2.0} for i in range(50)]
    clips.append({"asset": song, "src": 0.0, "dur": 7200.0, "kind": TrackKind.AUDIO, "at": 0.0})
    tl = b.timeline(proj, clips)
    ctx = load_context(ws, ws.repo.get(ReferenceTimeline, tl.id))
    tracemalloc.start()
    try:
        stats = compute_statistics([ctx], Provenance.TIMELINE)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert stats.beat_alignment is not None
    assert stats.beat_alignment.aligned_fraction == pytest.approx(1.0)
    assert peak < 60 * 2**20, f"peak {peak / 2**20:.0f} MiB"  # dense: ~900 MiB
