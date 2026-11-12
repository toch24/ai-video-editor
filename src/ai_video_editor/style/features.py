"""Feature vectors shared by the example store, retrieval and evaluation.

Signals that depend on the camera (sharpness, motion) are z-scored within a project so a
creator's preference for "steady" or "sharp" shots transfers between cameras.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ai_video_editor.domain.models import Shot

FEATURE_NAMES = ("log_duration", "speech", "motion_z", "sharpness_z", "brightness", "contrast")
FEATURE_SCALE = {
    "log_duration": 1.0,
    "speech": 2.0,
    "motion_z": 1.0,
    "sharpness_z": 1.0,
    "brightness": 4.0,
    "contrast": 4.0,
}


@dataclass(frozen=True)
class ProjectNorms:
    sharp_mean: float = 0.0
    sharp_std: float = 1.0
    motion_mean: float = 0.0
    motion_std: float = 1.0

    @classmethod
    def from_shots(cls, shots: list[Shot]) -> ProjectNorms:
        sharp = [math.log1p(s.quality.sharpness) for s in shots
                 if s.quality and s.quality.sharpness is not None]
        motion = [s.quality.motion for s in shots if s.quality and s.quality.motion is not None]
        return cls(
            sharp_mean=float(np.mean(sharp)) if sharp else 0.0,
            sharp_std=float(np.std(sharp)) or 1.0 if sharp else 1.0,
            motion_mean=float(np.mean(motion)) if motion else 0.0,
            motion_std=float(np.std(motion)) or 1.0 if motion else 1.0,
        )


def shot_features(
    shot: Shot | None, norms: ProjectNorms, *, duration: float | None = None,
    speech_ratio: float | None = None,
) -> dict[str, float]:
    dur = duration if duration is not None else (shot.duration_seconds if shot else 1.0)
    speech = speech_ratio if speech_ratio is not None else (
        shot.speech_ratio if shot and shot.speech_ratio is not None else 0.0)
    features = {"log_duration": math.log(max(dur, 0.1)), "speech": float(speech)}
    q = shot.quality if shot else None
    if q is not None:
        if q.motion is not None:
            features["motion_z"] = (q.motion - norms.motion_mean) / norms.motion_std
        if q.sharpness is not None:
            features["sharpness_z"] = (math.log1p(q.sharpness) - norms.sharp_mean) / norms.sharp_std
        if q.brightness is not None:
            features["brightness"] = q.brightness
        if q.contrast is not None:
            features["contrast"] = q.contrast
    return features


def feature_distance(a: dict[str, float], b: dict[str, float]) -> float:
    """Scaled Euclidean distance over the features both vectors have."""
    shared = [k for k in FEATURE_NAMES if k in a and k in b]
    if not shared:
        return float("inf")
    total = sum((FEATURE_SCALE[k] * (a[k] - b[k])) ** 2 for k in shared)
    return math.sqrt(total / len(shared))


def similarity(a: dict[str, float], b: dict[str, float]) -> float:
    d = feature_distance(a, b)
    return 0.0 if math.isinf(d) else math.exp(-d)
