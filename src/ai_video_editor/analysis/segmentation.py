"""Stage B: shot segmentation.

Detected segments are candidate editorial units, not proof of a camera cut or of a good
clip. Very short segments are merged into a neighbour and very long ones are split so
units stay manageable for long takes (talking heads, dashcam, stage recordings).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

from ai_video_editor.config import Settings
from ai_video_editor.errors import MediaError
from ai_video_editor.media.ffmpeg import FFmpeg
from ai_video_editor.tools import has_package


@dataclass(frozen=True)
class Segment:
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def boundaries_to_segments(cuts: list[float], duration: float) -> list[Segment]:
    points = [0.0, *sorted(c for c in cuts if 0.0 < c < duration), duration]
    return [Segment(a, b) for a, b in pairwise(points) if b - a > 1e-6]


def normalize_segments(
    segments: list[Segment], duration: float, *, min_seconds: float, max_seconds: float
) -> list[Segment]:
    """Merge segments shorter than ``min_seconds`` and split ones longer than ``max_seconds``."""
    if not segments:
        return [Segment(0.0, duration)] if duration > 0 else []
    merged: list[Segment] = []
    for seg in segments:
        if merged and seg.duration < min_seconds:
            prev = merged.pop()
            merged.append(Segment(prev.start, seg.end))
        else:
            merged.append(seg)
    if len(merged) > 1 and merged[0].duration < min_seconds:
        first, second = merged[0], merged[1]
        merged[:2] = [Segment(first.start, second.end)]
    out: list[Segment] = []
    for seg in merged:
        if max_seconds > 0 and seg.duration > max_seconds:
            parts = int(seg.duration // max_seconds) + 1
            step = seg.duration / parts
            out.extend(
                Segment(seg.start + i * step, seg.start + (i + 1) * step) for i in range(parts)
            )
        else:
            out.append(seg)
    return out


def detect_with_scenedetect(path: Path, threshold: float, min_seconds: float) -> list[float]:
    from scenedetect import ContentDetector, SceneManager, open_video

    video = open_video(str(path))
    fps = float(video.frame_rate) or 25.0
    manager = SceneManager()
    manager.auto_downscale = True
    manager.add_detector(
        ContentDetector(threshold=threshold, min_scene_len=max(1, int(round(min_seconds * fps))))
    )
    manager.detect_scenes(video=video, show_progress=False)
    scenes = manager.get_scene_list()
    # PySceneDetect 0.7 exposes ``seconds``; 0.6 only has ``get_seconds()``.
    return [
        float(start.seconds) if hasattr(start, "seconds") else start.get_seconds()
        for start, _ in scenes[1:]
    ]


_PTS_RE = re.compile(r"pts_time:\s*([0-9.]+)")


def detect_with_ffmpeg(ff: FFmpeg, path: Path, threshold: float) -> list[float]:
    """Scene-change detection with ffmpeg's ``scene`` score (0..1)."""
    proc = ff.run(
        [
            "-v", "info", "-i", str(path), "-an",
            "-vf", f"scale=160:-2,select='gt(scene\\,{threshold:.3f})',showinfo",
            "-f", "null", "-",
        ],
        timeout=None,
    )
    return [float(m.group(1)) for m in _PTS_RE.finditer(proc.stderr)]


def fixed_windows(duration: float, window: float) -> list[float]:
    if window <= 0:
        return []
    cuts, t = [], window
    while t < duration - 1e-6:
        cuts.append(t)
        t += window
    return cuts


def segment_media(
    ff: FFmpeg, path: Path, duration: float, settings: Settings, *, split_long: bool = True
) -> tuple[list[Segment], str]:
    """Return normalized segments and the method actually used.

    ``split_long=False`` keeps long segments whole; used for finished renders, where every
    boundary must be a real cut.
    """
    method = settings.segmenter
    if method == "auto":
        method = "scenedetect" if has_package("scenedetect") else "ffmpeg"
    if method == "scenedetect":
        if not has_package("scenedetect"):
            raise MediaError("segmenter 'scenedetect' requested but PySceneDetect is not installed")
        cuts = detect_with_scenedetect(path, settings.scene_threshold, settings.min_shot_seconds)
    elif method == "ffmpeg":
        # Map the PySceneDetect-style threshold (default 27) onto ffmpeg's 0..1 scene score.
        cuts = detect_with_ffmpeg(ff, path, min(max(settings.scene_threshold / 90.0, 0.05), 0.9))
    elif method == "fixed":
        cuts = fixed_windows(duration, settings.max_segment_seconds)
    elif method == "none":
        cuts = []
    else:  # pragma: no cover - validated by Settings
        raise MediaError(f"unknown segmenter {method}")
    segments = normalize_segments(
        boundaries_to_segments(cuts, duration),
        duration,
        min_seconds=settings.min_shot_seconds,
        max_seconds=settings.max_segment_seconds if split_long else 0.0,
    )
    return segments, method
