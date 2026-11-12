from __future__ import annotations

import itertools
from fractions import Fraction

from ai_video_editor.media.timebase import (
    frame_index,
    frames_between,
    is_ntsc,
    snap_to_frame,
    standard_rate,
)


def test_halves_round_up_consistently() -> None:
    # Banker's rounding would give 12 and 14; the grid must not depend on parity.
    assert frame_index(0.5, 25) == 13
    assert frame_index(0.54, 25) == 14
    assert frame_index(0.52, 25) == 13
    assert snap_to_frame(1.01, 25) == 1.0


def test_consecutive_ranges_never_drift() -> None:
    edges = [i * 0.5 for i in range(200)]
    assert sum(frames_between(a, b, 25) for a, b in itertools.pairwise(edges)) == \
        frame_index(edges[-1], 25)


def test_standard_rates() -> None:
    assert standard_rate(29.97) == Fraction(30000, 1001)
    assert standard_rate(23.976) == Fraction(24000, 1001)
    assert standard_rate(25.0) == Fraction(25)
    assert standard_rate(17.0) is None
    assert is_ntsc(59.94) and not is_ntsc(50)
