from __future__ import annotations

import numpy as np
import pytest

from ai_video_editor.analysis.audio import silence_ranges
from ai_video_editor.analysis.segmentation import (
    Segment,
    boundaries_to_segments,
    fixed_windows,
    normalize_segments,
)
from ai_video_editor.analysis.transcription import parse_subtitles
from ai_video_editor.media.images import dhash, hamming, laplacian_variance


def test_boundaries_and_normalization() -> None:
    segs = boundaries_to_segments([2.0, 2.1, 5.0, 99.0], 10.0)
    assert [(s.start, s.end) for s in segs] == [(0, 2.0), (2.0, 2.1), (2.1, 5.0), (5.0, 10.0)]
    norm = normalize_segments(segs, 10.0, min_seconds=0.4, max_seconds=4.0)
    # 0.1 s sliver merged backwards; 5 s tail split in two.
    assert [(round(s.start, 2), round(s.end, 2)) for s in norm] == [
        (0.0, 2.1), (2.1, 5.0), (5.0, 7.5), (7.5, 10.0)
    ]
    assert normalize_segments([], 3.0, min_seconds=0.4, max_seconds=0) == [Segment(0.0, 3.0)]
    first_short = normalize_segments([Segment(0, 0.1), Segment(0.1, 3)], 3.0,
                                     min_seconds=0.4, max_seconds=0)
    assert first_short == [Segment(0, 3)]
    assert fixed_windows(10, 4) == [4, 8]


def test_parse_srt_and_vtt() -> None:
    srt = (
        "1\n00:00:01,000 --> 00:00:02,500\nHello <i>there</i>\n\n"
        "2\n00:00:03,000 --> 00:00:04,000\nSecond\nline\n"
    )
    segs = parse_subtitles(srt)
    assert [(s.start, s.end, s.text) for s in segs] == [
        (1.0, 2.5, "Hello there"), (3.0, 4.0, "Second line")
    ]
    vtt = (
        "WEBVTT\n\nintro\n00:01.000 --> 00:02.000 align:start\nHi\n\n"
        "01:00:00.500 --> 01:00:01.000\nLate\n"
    )
    segs = parse_subtitles(vtt)
    assert segs[0].start == pytest.approx(1.0) and segs[0].text == "Hi"
    assert segs[1].start == pytest.approx(3600.5)


def test_silence_ranges() -> None:
    curve = np.array([-20] * 10 + [-80] * 8 + [-20] * 3 + [-80] * 2, dtype=float)
    assert silence_ranges(curve, 0.1, threshold_db=-50, min_seconds=0.5) == [(1.0, 1.8)]


def test_image_signals() -> None:
    rng = np.random.default_rng(0)
    noisy = rng.integers(0, 255, (90, 160)).astype(np.uint8)
    flat = np.full((90, 160), 128, dtype=np.uint8)
    assert laplacian_variance(noisy) > laplacian_variance(flat) == 0
    gradient = np.tile(np.arange(160, dtype=np.uint8), (90, 1))
    assert hamming(dhash(gradient), dhash(gradient)) == 0
    assert hamming(dhash(gradient), dhash(gradient[:, ::-1])) > 40
