"""Where speech is, and the pauses between it, for pause tightening.

Shared by the profile statistics (which pauses did the creator keep inside a clip, and
which did they cut out with a jump cut) and the planner (split a speech clip at pauses
longer than the creator's maximum kept pause).

A *span* is the spoken extent of one transcript segment, in source seconds:

- with word timestamps: from the first word's start to the last word's end;
- without them: the segment's own range, with silent edges trimmed off when the asset's
  silence detection is reliable (subtitle files and some transcribers keep a segment on
  screen through the pause that follows it);
- otherwise: the segment's range as given.

A *pause* is the gap between consecutive spans. Pauses are only ever looked for between
segments, never inside one, so a cut placed in a pause never lands inside a word or a
sentence segment. Nothing here depends on the kind of content.
"""

from __future__ import annotations

import bisect
import itertools
from dataclasses import dataclass

from ai_video_editor.domain.models import AudioFeatures, Transcript, TranscriptSegment
from ai_video_editor.media.timebase import frames_between

# Gaps shorter than this between segments are breaths, not pauses.
MIN_PAUSE = 0.2
# Silence detection is unreliable for an asset when it marks more than this share of the
# transcribed speech as silent (quiet or very dynamic speech under a relative threshold).
MAX_SILENT_SPEECH_SHARE = 0.35
# A silent edge may trim a segment only while this share of it (and MIN_SPAN) remains.
MIN_KEPT_SEGMENT_SHARE = 0.5
MIN_SPAN = 0.3
# Silence ranges are measured on a hop grid; allow a little slack at the segment edge.
EDGE_SLACK = 0.15
MAX_SILENCE_HOP = 0.25


@dataclass(frozen=True)
class Pause:
    start: float  # end of the speech before it
    end: float  # start of the speech after it

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class SpeechTiming:
    """Spoken spans of one asset, sorted by start, and how their edges were found."""

    spans: list[tuple[float, float]]
    method: str  # "words", "silence", "segments" or a "+"-joined mix

    def __post_init__(self) -> None:
        self.spans = sorted(self.spans)
        self._starts = [s for s, _ in self.spans]
        # Latest speech end so far: overlapping spans count as continuous speech.
        self._reach = list(itertools.accumulate((e for _, e in self.spans), max))

    def pauses(self, lo: float = float("-inf"), hi: float = float("inf"), *,
               min_pause: float = MIN_PAUSE) -> list[Pause]:
        """Pauses at least ``min_pause`` long between speech that overlaps ``(lo, hi)``
        on both sides."""
        out: list[Pause] = []
        i = max(1, bisect.bisect_right(self._starts, lo))
        while i < len(self.spans) and self._starts[i] < hi:
            before = self._reach[i - 1]
            if before > lo and self._starts[i] - before >= min_pause:
                out.append(Pause(before, self._starts[i]))
            i += 1
        return out

    def pause_containing(self, a: float, b: float, *, slack: float = 0.05) -> Pause | None:
        """The pause that contains the source range ``[a, b]``, if it holds no speech."""
        for p in self.pauses(a - 60.0, b + 60.0, min_pause=0.0):
            if p.start <= a + slack and p.end >= b - slack:
                return p
        return None


def _merged(ranges: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for a, b in sorted(r for r in ranges if r[1] > r[0]):
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def _silent_seconds(silences: list[tuple[float, float]], start: float, end: float) -> float:
    """Silence inside ``[start, end]``; ``silences`` sorted and disjoint."""
    total = 0.0
    k = max(0, bisect.bisect_right(silences, (start, float("inf"))) - 1)
    while k < len(silences) and silences[k][0] < end:
        a, b = silences[k]
        total += max(0.0, min(b, end) - max(a, start))
        k += 1
    return total


def silence_reliable(transcript: Transcript, audio: AudioFeatures | None) -> bool:
    """Whether the asset's silence ranges can refine segment edges.

    They cannot when there are none, when the analysis hop is coarse, or when they mark a
    large share of the transcribed speech as silent (the relative threshold then caught
    quiet speech, not pauses).
    """
    if audio is None or not audio.silence_ranges or audio.hop_seconds > MAX_SILENCE_HOP:
        return False
    silences = _merged(audio.silence_ranges)
    segments = [(s.start, s.end) for s in transcript.segments if s.end > s.start]
    total = sum(e - s for s, e in segments)
    if total <= 0:
        return False
    silent = sum(_silent_seconds(silences, s, e) for s, e in segments)
    return silent / total <= MAX_SILENT_SPEECH_SHARE


def _word_span(seg: TranscriptSegment) -> tuple[float, float] | None:
    words = [w for w in (seg.words or []) if w.end > w.start and w.text.strip()]
    if not words:
        return None
    return min(w.start for w in words), max(w.end for w in words)


def _silence_trimmed(seg: TranscriptSegment, silences: list[tuple[float, float]]
                     ) -> tuple[float, float]:
    """The segment with silent edges removed; never split in the middle.

    ``silences`` are sorted and disjoint; only those reaching the segment are visited.
    """
    start, end = seg.start, seg.end
    k = max(0, bisect.bisect_right(silences, (start - EDGE_SLACK, float("inf"))) - 1)
    near = []
    while k < len(silences) and silences[k][0] < end:
        near.append(silences[k])
        k += 1
    for a, b in near:
        if a <= start + EDGE_SLACK and start < b < end:
            start = max(start, b)  # silence runs into the segment's start
        if start < a < end and b >= end - EDGE_SLACK:
            end = min(end, a)  # silence runs out of the segment's end
    length = seg.end - seg.start
    if end - start < max(MIN_SPAN, MIN_KEPT_SEGMENT_SHARE * length):
        return seg.start, seg.end  # most of it "silent": quiet speech, keep it whole
    return start, end


def speech_timing(transcript: Transcript | None, audio: AudioFeatures | None = None
                  ) -> SpeechTiming:
    if transcript is None:
        return SpeechTiming([], "none")
    silences = _merged(audio.silence_ranges) if audio is not None and \
        silence_reliable(transcript, audio) else []
    spans: list[tuple[float, float]] = []
    methods: set[str] = set()
    for seg in transcript.segments:
        if not seg.text.strip() or seg.end <= seg.start:
            continue
        span = _word_span(seg)
        if span is not None:
            methods.add("words")
        elif silences:
            span = _silence_trimmed(seg, silences)
            methods.add("silence" if span != (seg.start, seg.end) else "segments")
        else:
            span = (seg.start, seg.end)
            methods.add("segments")
        spans.append(span)
    spans.sort()
    order = ["words", "silence", "segments"]
    return SpeechTiming(spans, "+".join(m for m in order if m in methods) or "none")


@dataclass(frozen=True)
class Tightening:
    pieces: list[tuple[float, float]]  # kept source ranges, in order
    removed: list[Pause]  # the source ranges cut out


def tighten(timing: SpeechTiming, start: float, end: float, *, max_kept: float,
            keep_pre: float, keep_post: float, min_piece: float,
            fps: float | None = None) -> Tightening:
    """Split ``[start, end]`` at pauses longer than ``max_kept``.

    Each cut keeps ``keep_post`` after the speech before it and ``keep_pre`` before the
    speech after it (scaled down together if they would exceed ``max_kept``), so the
    jump cut leaves the creator's own padding. A cut is skipped when it would leave a
    piece shorter than ``min_piece`` or remove less than one frame at ``fps``.
    """
    keep_pre, keep_post = max(0.0, keep_pre), max(0.0, keep_post)
    if keep_pre + keep_post > max_kept > 0:
        scale = max_kept / (keep_pre + keep_post)
        keep_pre, keep_post = keep_pre * scale, keep_post * scale
    cuts: list[Pause] = []
    for p in timing.pauses(start, end):
        if p.duration <= max_kept or p.start <= start or p.end >= end:
            continue
        cut = Pause(p.start + keep_post, p.end - keep_pre)
        if cut.duration <= 0:
            continue
        if fps and frames_between(cut.start, cut.end, fps) < 1:
            continue
        cuts.append(cut)
    accepted: list[Pause] = []
    cursor = start
    for cut in cuts:
        if cut.start - cursor >= min_piece:
            accepted.append(cut)
            cursor = cut.end
    while accepted and end - accepted[-1].end < min_piece:
        accepted.pop()  # the last piece would be too short: keep that pause
    pieces: list[tuple[float, float]] = []
    cursor = start
    for cut in accepted:
        pieces.append((cursor, cut.start))
        cursor = cut.end
    pieces.append((cursor, end))
    return Tightening(pieces, accepted)
