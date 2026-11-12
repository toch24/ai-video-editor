"""Neutral fallbacks used only when a creator has no data for a value.

They are deliberately generic (not tuned to any genre) and every use is labelled with
``Provenance.DEFAULT`` in plans and reports.
"""

from __future__ import annotations

from ai_video_editor.domain.profile import Distribution, EditDriver


def _dist(median: float, spread: float, lo: float, hi: float) -> Distribution:
    return Distribution(
        n=0, mean=median, median=median,
        p10=max(lo, median / spread**1.6), p25=max(lo, median / spread),
        p75=min(hi, median * spread), p90=min(hi, median * spread**1.6),
        min=lo, max=hi,
    )


DEFAULT_SHOT_DURATION: dict[EditDriver, Distribution] = {
    EditDriver.MUSIC: _dist(2.4, 1.5, 0.8, 8.0),
    EditDriver.VISUAL: _dist(3.5, 1.5, 1.2, 12.0),
    EditDriver.SPEECH: _dist(6.0, 1.7, 1.5, 30.0),
    EditDriver.MIXED: _dist(4.5, 1.6, 1.0, 20.0),
}
DEFAULT_OVERLAY_DURATION = _dist(3.0, 1.4, 1.2, 8.0)
DEFAULT_SPEECH_PAD_PRE = 0.12
DEFAULT_SPEECH_PAD_POST = 0.25
DEFAULT_BEATS_PER_SHOT = 4.0
DEFAULT_TRANSITION_SECONDS = 0.5
# Cover a jump cut with a cutaway when the creator's data does not say otherwise.
DEFAULT_COVER_JUMP_CUTS = True
DEFAULT_OVERLAYS_PER_MINUTE = 3.0
