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
    cues: list[Cue] = []
    limit = max_chars * max_lines
    for start, end, text in ranges:
        words = text.split()
        if not words:
            continue
        chunks, current = [], ""
        for word in words:
            candidate = f"{current} {word}".strip()
            if len(candidate) > limit and current:
                chunks.append(current)
                current = word
            else:
                current = candidate
        chunks.append(current)
        total_chars = sum(len(c) for c in chunks)
        t = start
        for chunk in chunks:
            span = (end - start) * len(chunk) / max(total_chars, 1)
            wrapped = "\n".join(textwrap.wrap(chunk, max_chars)[:max_lines])
            cues.append(Cue(round(t, 3), round(t + span, 3), wrapped))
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
