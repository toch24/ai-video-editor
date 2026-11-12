"""Captions in program time, built from transcripts of the V1 clips that carry sound."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path

from ai_video_editor.domain.models import Transcript
from ai_video_editor.domain.plan import EditPlan, Track
from ai_video_editor.workspace import Workspace


@dataclass(frozen=True)
class Cue:
    start: float
    end: float
    text: str


def speech_ranges(ws: Workspace, plan: EditPlan) -> list[tuple[float, float, str]]:
    """Transcript segments mapped onto the program timeline (V1 clips with sound)."""
    out: list[tuple[float, float, str]] = []
    clips = [c for c in plan.track_clips(Track.V1) if c.use_source_audio]
    ids = sorted({c.media_asset_id for c in clips})
    transcripts = {t.media_asset_id: t for t in ws.repo.list(Transcript, media_asset_id=ids)}
    for clip in clips:
        tr = transcripts.get(clip.media_asset_id)
        if tr is None:
            continue
        for seg in tr.segments:
            a = max(seg.start, clip.source_start_seconds)
            b = min(seg.end, clip.source_end_seconds)
            if b - a <= 0.05:
                continue
            t0 = clip.timeline_start_seconds + (a - clip.source_start_seconds) / clip.speed
            t1 = clip.timeline_start_seconds + (b - clip.source_start_seconds) / clip.speed
            # Keep only the share of the sentence that is actually in the clip.
            full = max(seg.end - seg.start, 1e-6)
            text = seg.text.strip()
            if (b - a) / full < 0.6 and seg.words:
                text = " ".join(w.text for w in seg.words if a <= w.start < b).strip() or text
            out.append((t0, t1, text))
    return sorted(out)


def build_cues(ranges: list[tuple[float, float, str]], *, max_chars: int, max_lines: int
               ) -> list[Cue]:
    """Wrap each range's text into lines first, then group lines into cues.

    Packing by character count and wrapping afterwards can need one line more than
    ``max_lines`` and lose it; wrapping first never drops a word. A word longer than a
    line keeps a line of its own rather than being split.
    """
    cues: list[Cue] = []
    for start, end, text in ranges:
        lines = textwrap.wrap(" ".join(text.split()), max_chars, break_long_words=False,
                              break_on_hyphens=False)
        if not lines:
            continue
        groups = [lines[i:i + max_lines] for i in range(0, len(lines), max_lines)]
        sizes = [len(" ".join(g)) for g in groups]
        total = max(sum(sizes), 1)
        t = start
        for group, size in zip(groups, sizes, strict=True):
            span = (end - start) * size / total
            cues.append(Cue(round(t, 3), round(t + span, 3), "\n".join(group)))
            t += span
    return cues


def _ts(t: float) -> str:
    ms = max(0, round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(cues: list[Cue], path: Path) -> Path:
    blocks = [f"{i}\n{_ts(c.start)} --> {_ts(c.end)}\n{c.text}\n" for i, c in enumerate(cues, 1)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path
