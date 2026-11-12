"""Stages C and F (model-free part): frame sampling, quality signals, visual fingerprints.

One low-resolution, low-frame-rate decode per asset produces everything: representative
frames for each shot, per-sample sharpness/brightness/motion curves (used later to pick
the best window inside a shot), a perceptual hash for near-duplicate detection and a
small colour/layout embedding for visual similarity. No model is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ai_video_editor.config import Settings
from ai_video_editor.domain.models import MediaAsset, QualitySignals, Shot
from ai_video_editor.ingest.inventory import display_dimensions
from ai_video_editor.media.ffmpeg import FFmpeg
from ai_video_editor.media.images import (
    color_histogram,
    dhash,
    laplacian_variance,
    resize_area,
    to_gray,
    write_image,
)

VISUAL_METHOD = "luma-v1"
EMBED_METHOD = "visual-hist-v1"


@dataclass
class VisualSamples:
    fps: float
    times: np.ndarray
    sharpness: np.ndarray
    brightness: np.ndarray
    contrast: np.ndarray
    motion: np.ndarray

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, fps=np.array([self.fps]), times=self.times, sharpness=self.sharpness,
            brightness=self.brightness, contrast=self.contrast, motion=self.motion,
        )

    @classmethod
    def load(cls, path: Path) -> VisualSamples:
        data = np.load(path)
        return cls(
            fps=float(data["fps"][0]), times=data["times"], sharpness=data["sharpness"],
            brightness=data["brightness"], contrast=data["contrast"], motion=data["motion"],
        )

    def window(self, start: float, end: float) -> np.ndarray:
        """Indices of samples inside [start, end)."""
        return np.nonzero((self.times >= start) & (self.times < end))[0]


def frame_fractions(count: int) -> list[float]:
    if count <= 1:
        return [0.5]
    return list(np.linspace(0.15, 0.85, count))


def _sample_size(asset: MediaAsset, width: int) -> tuple[int, int]:
    # Display size, not coded size: anamorphic frames are stretched back to their shape.
    size = display_dimensions(asset) or (16, 9)
    height = max(16, int(round(width * size[1] / max(size[0], 1) / 2)) * 2)
    return width, height


def analyze_visual(
    ff: FFmpeg,
    path: Path,
    asset: MediaAsset,
    shots: list[Shot],
    settings: Settings,
    *,
    frames_dir: Path,
    samples_path: Path,
    embeddings_path: Path,
) -> VisualSamples:
    """Update ``shots`` in place with frames, quality, dhash and embedding refs."""
    fps = settings.visual_sample_fps
    width, height = _sample_size(asset, settings.frame_width)
    fractions = frame_fractions(settings.frames_per_shot)

    save_at: dict[int, list[tuple[int, int]]] = {}
    middle_at: dict[int, list[int]] = {}
    for si, shot in enumerate(shots):
        for fi, frac in enumerate(fractions):
            t = shot.source_start_seconds + frac * shot.duration_seconds
            save_at.setdefault(int(round(t * fps)), []).append((si, fi))
        t_mid = shot.source_start_seconds + 0.5 * shot.duration_seconds
        middle_at.setdefault(int(round(t_mid * fps)), []).append(si)

    frame_paths: dict[tuple[int, int], str] = {}
    hashes: dict[int, str] = {}
    vectors: dict[int, np.ndarray] = {}
    times, sharp, bright, contrast, motion = [], [], [], [], []
    prev_gray: np.ndarray | None = None
    for k, rgb in enumerate(ff.iter_rgb_frames(path, fps=fps, width=width, height=height)):
        gray = to_gray(rgb)
        times.append(k / fps)
        sharp.append(laplacian_variance(gray))
        bright.append(float(gray.mean()) / 255.0)
        contrast.append(float(gray.std()) / 255.0)
        motion.append(
            0.0 if prev_gray is None
            else float(np.abs(gray.astype(np.int16) - prev_gray.astype(np.int16)).mean()) / 255.0
        )
        prev_gray = gray
        for si, fi in save_at.get(k, []):
            stem = frames_dir / f"{shots[si].index:05d}_{fi}"
            frame_paths[(si, fi)] = str(write_image(stem, rgb))
        for si in middle_at.get(k, []):
            hashes[si] = dhash(gray)
            vectors[si] = _embed(rgb, gray)

    samples = VisualSamples(
        fps=fps,
        times=np.asarray(times, dtype=np.float64),
        sharpness=np.asarray(sharp, dtype=np.float64),
        brightness=np.asarray(bright, dtype=np.float64),
        contrast=np.asarray(contrast, dtype=np.float64),
        motion=np.asarray(motion, dtype=np.float64),
    )
    samples.save(samples_path)

    matrix = np.zeros((len(shots), 128), dtype=np.float32)
    for si, shot in enumerate(shots):
        idx = samples.window(shot.source_start_seconds, shot.source_end_seconds)
        if idx.size == 0 and samples.times.size:
            mid = shot.source_start_seconds + 0.5 * shot.duration_seconds
            idx = np.array([int(np.argmin(np.abs(samples.times - mid)))])
        if idx.size:
            # Motion of the first sample in a shot measures the cut, not the shot.
            mot_idx = idx[1:] if idx.size > 1 else idx
            shot.quality = QualitySignals(
                sharpness=float(samples.sharpness[idx].mean()),
                brightness=float(samples.brightness[idx].mean()),
                contrast=float(samples.contrast[idx].mean()),
                motion=float(samples.motion[mot_idx].mean()),
                black_ratio=float(
                    np.mean((samples.brightness[idx] < 0.06) & (samples.contrast[idx] < 0.03))
                ),
                method=VISUAL_METHOD,
            )
        paths = []
        for fi, frac in enumerate(fractions):
            existing = frame_paths.get((si, fi))
            if existing is None:  # stream ended early or shot too short for the sample rate
                t = shot.source_start_seconds + frac * shot.duration_seconds
                out = frames_dir / f"{shot.index:05d}_{fi}.jpg"
                try:
                    existing = str(ff.extract_frame(path, t, out, width=width))
                except Exception:
                    existing = None
            if existing:
                paths.append(existing)
        shot.representative_frame_paths = paths
        shot.dhash = hashes.get(si)
        if si in vectors:
            matrix[si] = vectors[si]
            shot.embedding_ref = f"{EMBED_METHOD}:{embeddings_path.name}:{si}"
        else:
            shot.embedding_ref = None
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, matrix)
    return samples


def _embed(rgb: np.ndarray, gray: np.ndarray) -> np.ndarray:
    hist = np.sqrt(color_histogram(rgb, bins=4))  # Hellinger-style
    thumb = resize_area(gray.astype(np.float64), 8, 8).flatten()
    thumb = (thumb - thumb.mean()) / (thumb.std() + 1e-6)
    vec = np.concatenate([hist, 0.25 * thumb / 8.0])
    norm = np.linalg.norm(vec)
    return (vec / norm if norm > 0 else vec).astype(np.float32)


def load_shot_embedding(cache_dir: Path, embedding_ref: str | None) -> np.ndarray | None:
    if not embedding_ref:
        return None
    try:
        method, filename, row = embedding_ref.split(":")
    except ValueError:
        return None
    path = cache_dir / "embeddings" / filename
    if method != EMBED_METHOD or not path.exists():
        return None
    matrix = np.load(path, mmap_mode="r")
    i = int(row)
    return np.asarray(matrix[i]) if i < len(matrix) else None
