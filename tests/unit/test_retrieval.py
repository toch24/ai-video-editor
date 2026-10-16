from __future__ import annotations

import numpy as np
import pytest

from ai_video_editor.analysis.visual import VisualSamples
from ai_video_editor.domain.common import Provenance
from ai_video_editor.domain.models import EditExample, TranscriptSegment
from ai_video_editor.retrieval.candidates import (
    CandidatePool,
    Ranker,
    diverse_top,
    merge_speech_segments,
)
from ai_video_editor.retrieval.text import BM25, tokenize
from tests.builders import Builder


def test_tokenize_and_bm25() -> None:
    assert tokenize("The beaches, walking!") == ["beach", "walk"]
    index = BM25(["sunset over the beach", "city street at night", "beach volleyball"])
    scores = index.normalized_scores("beach sunset")
    assert scores[0] == 1.0 and scores[1] == 0.0 and 0 < scores[2] < 1


def test_merge_speech_segments() -> None:
    segs = [TranscriptSegment(start=a, end=b, text=t) for a, b, t in [
        (0.0, 2.0, "one"), (2.3, 4.0, "two"), (6.0, 7.0, "three"), (7.1, 7.5, " "),
    ]]
    groups = merge_speech_segments(segs)
    assert [[s.text for s in g] for g in groups] == [["one", "two"], ["three"]]
    long = [TranscriptSegment(start=i * 4.0, end=i * 4.0 + 3.8, text=f"s{i}") for i in range(6)]
    assert all(g[-1].end - g[0].start <= 15.0 for g in merge_speech_segments(long))


@pytest.fixture
def library(ws):
    b = Builder(ws.repo)
    proj = b.project("new", ["vlog"])
    talk = b.asset(proj, "talking_head.mp4", 30.0, transcript=[
        (1.0, 3.0, "We finally made it to the beach."),
        (3.2, 5.0, "The water is so clear."),
        (9.0, 11.0, "Let's grab some food in the city."),
    ])
    b.shots(talk, [0, 15, 30], speech_ratio=0.6)
    beach = b.asset(proj, "beach_sunset.mp4", 8.0, minutes=10, transcript=[])
    b.shots(beach, [0, 4, 8], motion=0.08, speech_ratio=0.0)
    city = b.asset(proj, "city_street.mp4", 8.0, minutes=20, transcript=[])
    b.shots(city, [0, 4, 8], motion=0.01, speech_ratio=0.0)
    dark = b.asset(proj, "night_dark.mp4", 4.0, minutes=30, transcript=[])
    b.shots(dark, [0, 4], brightness=0.03, speech_ratio=0.0)
    return proj, {"talk": talk, "beach": beach, "city": city, "dark": dark}


def test_pool_builds_speech_and_visual_units(ws, library) -> None:
    proj, assets = library
    pool = CandidatePool(ws, proj)
    speech = [c for c in pool.candidates if c.kind == "speech"]
    visual = [c for c in pool.candidates if c.kind == "visual"]
    assert [(c.source_start, c.source_end) for c in speech] == [(1.0, 5.0), (9.0, 11.0)]
    assert speech[0].sentences == [(1.0, 3.0), (3.2, 5.0)]
    # Talking-head shots are represented by speech units, not as visual units.
    assert {c.media_asset_id for c in visual} == {
        assets["beach"].id, assets["city"].id, assets["dark"].id}
    # Shots of 2 s or more lose a little at each edge (camera start/stop).
    beach0 = next(c for c in visual if c.media_asset_id == assets["beach"].id)
    assert (beach0.source_start, beach0.source_end) == (0.25, 3.75)
    dark = next(c for c in visual if c.media_asset_id == assets["dark"].id)
    assert "very dark" in dark.quality_notes
    assert dark.quality < beach0.quality
    assert pool.sentence_trim(speech[0], 2.5) == (1.0, 3.0)


def test_rank_by_relevance_and_quality_without_examples(ws, library) -> None:
    proj, assets = library
    pool = CandidatePool(ws, proj)
    ranked = Ranker(ws, pool).rank("beach")
    top = ranked[:3]
    assert any(c.media_asset_id == assets["beach"].id for c in top)
    assert any(c.kind == "speech" and "beach" in c.text for c in top)
    assert all(c.media_asset_id != assets["city"].id for c in top)
    assert "matches the brief" in ranked[0].explanation
    assert all("preference" not in c.components for c in ranked)
    quality_only = Ranker(ws, pool).rank(None)
    assert quality_only[-1].media_asset_id == assets["dark"].id


def test_examples_shift_ranking_and_provide_evidence(ws, library) -> None:
    proj, assets = library
    pool = CandidatePool(ws, proj)
    city = next(c for c in pool.candidates if c.media_asset_id == assets["city"].id)
    beach = next(c for c in pool.candidates if c.media_asset_id == assets["beach"].id)
    # This creator keeps calm, low-motion shots and drops busy ones.
    positives = [EditExample(id=f"pos{i}", selected=True, category="visual",
                             features=dict(city.features), provenance=Provenance.TIMELINE)
                 for i in range(3)]
    negatives = [EditExample(id=f"neg{i}", selected=False, category="visual",
                             features=dict(beach.features), provenance=Provenance.TIMELINE)
                 for i in range(3)]
    ranked = Ranker(ws, pool, examples=positives + negatives).rank(None)
    visual = [c for c in ranked if c.kind == "visual" and "very dark" not in c.quality_notes]
    assert visual[0].media_asset_id == assets["city"].id
    assert visual[0].components["preference"] > visual[-1].components["preference"]
    assert visual[0].evidence[0].startswith("pos")
    assert "kept" in visual[0].explanation


def test_alternate_takes_are_deduplicated(ws) -> None:
    b = Builder(ws.repo)
    proj = b.project("film", ["film"])
    for take in range(3):
        a = b.asset(proj, f"scene12_take{take}.mov", 6.0, minutes=take,
                    transcript=[(1.0, 4.0, "I told you never to come back here.")])
        b.shots(a, [0, 6], speech_ratio=0.5, sharpness=100.0 + 50 * take)
    other = b.asset(proj, "scene13_take1.mov", 6.0, minutes=9,
                    transcript=[(0.5, 3.0, "Then why did you leave the door open?")])
    b.shots(other, [0, 6], speech_ratio=0.4)
    pool = CandidatePool(ws, proj)
    ranked = Ranker(ws, pool).rank(None)
    chosen = diverse_top(ranked, 10)
    texts = sorted(c.text for c in chosen if c.kind == "speech")
    assert texts == ["I told you never to come back here.",
                     "Then why did you leave the door open?"]
    # The sharpest take of the repeated line wins.
    best = next(c for c in chosen if "never" in c.text)
    assert best.filename == "scene12_take2.mov"


def test_best_window_prefers_sharp_steady_part(ws, library) -> None:
    proj, assets = library
    times = np.arange(0, 8, 0.25)
    sharp = np.where(times >= 2.0, 500.0, 20.0)
    VisualSamples(fps=4.0, times=times, sharpness=sharp, brightness=np.full_like(times, 0.5),
                  contrast=np.full_like(times, 0.2), motion=np.zeros_like(times)
                  ).save(ws.settings.cache_dir / "visual" / f"{assets['beach'].id}.npz")
    pool = CandidatePool(ws, proj)
    beach0 = next(c for c in pool.candidates if c.media_asset_id == assets["beach"].id)
    start, end = pool.best_window(beach0, 1.5)
    assert end - start == pytest.approx(1.5)
    assert start >= 2.0 - 1e-6
    assert pool.best_window(beach0, 10.0) == (beach0.source_start, beach0.source_end)


def test_pool_without_any_analysis_is_empty_not_error(ws) -> None:
    b = Builder(ws.repo)
    proj = b.project("raw")
    b.asset(proj, "unanalyzed.mp4", 5.0)
    pool = CandidatePool(ws, proj)
    assert pool.candidates == []
    assert Ranker(ws, pool).rank("anything") == []
