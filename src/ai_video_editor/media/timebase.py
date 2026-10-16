"""One frame grid for the whole program: rendering, export and import must agree.

Python's ``round()`` rounds halves to even, so ``round(12.5) == 12`` but
``round(13.5) == 14``. Rounding clip edges and transition lengths with it lets frame
positions drift apart. Every frame computation goes through these helpers instead.
"""

from __future__ import annotations

import math
from fractions import Fraction

# Standard rates expressed exactly; NTSC rates are 1000/1001 of the integer rate.
_STANDARD_RATES = [
    Fraction(24000, 1001), Fraction(24), Fraction(25), Fraction(30000, 1001), Fraction(30),
    Fraction(48), Fraction(50), Fraction(60000, 1001), Fraction(60), Fraction(120000, 1001),
    Fraction(120),
]


def frame_index(seconds: float, fps: float) -> int:
    """Nearest frame number at ``fps``, rounding exact halves up."""
    return math.floor(seconds * fps + 0.5 + 1e-9)


def snap_to_frame(seconds: float, fps: float) -> float:
    return frame_index(seconds, fps) / fps


def frames_between(start: float, end: float, fps: float) -> int:
    """Frames a range occupies when both edges snap to the same grid (never drifts)."""
    return frame_index(end, fps) - frame_index(start, fps)


def standard_rate(fps: float, tolerance: float = 0.01) -> Fraction | None:
    """The exact standard rate ``fps`` approximates (29.97 -> 30000/1001), if any."""
    best = min(_STANDARD_RATES, key=lambda r: abs(float(r) - fps))
    return best if abs(float(best) - fps) <= tolerance else None


def is_ntsc(fps: float) -> bool:
    rate = standard_rate(fps)
    return rate is not None and rate.denominator == 1001
