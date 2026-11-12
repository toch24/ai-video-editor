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

import numpy as np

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


class StuckDecodeError(MediaError):
    """PySceneDetect's decoder returned one unchanging image for a file whose picture moves."""


class DecodeWatcher:
    """A no-op scene detector that remembers whether every decoded frame was identical.

    OpenCV's bundled FFmpeg (opencv-python 5.0) cannot convert interlaced MPEG-2: the
    conversion fails and every "frame" is the same unwritten buffer (black, or leftovers
    of earlier OpenCV work), so no cut is ever found. Riding along in the same decode pass
    costs one comparison per downscaled frame.
    """

    def __init__(self) -> None:
        self.frames = 0
        self.constant = True
        self._first: np.ndarray | None = None

    def process_frame(self, *args: object) -> list[object]:
        frame = args[-1]
        self.frames += 1
        if self.constant and isinstance(frame, np.ndarray):
            if self._first is None:
                self._first = frame.copy()
            elif frame.shape != self._first.shape or not np.array_equal(frame, self._first):
                self.constant = False
                self._first = None
        return []

    # The rest of PySceneDetect's detector interface (0.6 and 0.7).
    stats_manager = None

    def get_metrics(self) -> list[str]:
        return []

    def post_process(self, *_args: object) -> list[object]:
        return []

    @property
    def event_buffer_length(self) -> int:
        return 0

    def is_processing_required(self, *_args: object) -> bool:
        return True

    def stats_manager_required(self) -> bool:
        return False


def _picture_changes(ff: FFmpeg, path: Path, duration: float | None) -> bool:
    """Whether ffmpeg decodes a changing picture from a few spread-out frames."""
    fps = 8.0 / max(duration or 8.0, 1.0)
    first: np.ndarray | None = None
    for i, frame in enumerate(ff.iter_gray_frames(path, fps=fps, width=64, height=36)):
        if first is None:
            first = frame.astype(np.int16)
        elif float(np.abs(frame.astype(np.int16) - first).mean()) > 2.0:
            return True
        if i >= 10:
            break
    return False


def detect_with_scenedetect(
    path: Path, threshold: float, min_seconds: float, *, ff: FFmpeg | None = None,
    duration: float | None = None,
) -> list[float]:
    from scenedetect import ContentDetector, SceneManager, open_video

    video = open_video(str(path))
    fps = float(video.frame_rate) or 25.0
    manager = SceneManager()
    manager.auto_downscale = True
    manager.add_detector(
        ContentDetector(threshold=threshold, min_scene_len=max(1, int(round(min_seconds * fps))))
    )
    watcher = DecodeWatcher()
    manager.add_detector(watcher)
    manager.detect_scenes(video=video, show_progress=False)
    scenes = manager.get_scene_list()
    if watcher.constant and watcher.frames > 1 and _picture_changes(ff or FFmpeg(), path,
                                                                    duration):
        raise StuckDecodeError(
            f"PySceneDetect decoded {watcher.frames} identical frames from {path.name}, "
            "whose picture changes (an OpenCV decoder limitation, e.g. interlaced video)"
        )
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


def _ffmpeg_threshold(settings: Settings) -> float:
    # Map the PySceneDetect-style threshold (default 27) onto ffmpeg's 0..1 scene score.
    return min(max(settings.scene_threshold / 90.0, 0.05), 0.9)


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
        try:
            cuts = detect_with_scenedetect(
                path, settings.scene_threshold, settings.min_shot_seconds, ff=ff,
                duration=duration,
            )
        except StuckDecodeError:
            method = "ffmpeg"  # recorded as the method actually used
            cuts = detect_with_ffmpeg(ff, path, _ffmpeg_threshold(settings))
    elif method == "ffmpeg":
        cuts = detect_with_ffmpeg(ff, path, _ffmpeg_threshold(settings))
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
