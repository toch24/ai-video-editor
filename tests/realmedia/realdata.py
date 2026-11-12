"""Facts about the real samples, established independently of the code under test.

Every cut list below was checked by eye on frame contact sheets (see
docs/real-media-testing.md, "Ground truth"); PySceneDetect's golden files are used as
fetched. Times are seconds of file time.
"""

from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path

# goldeneye.mp4 (23.976 fps): PySceneDetect's 21 ContentDetector cuts (each checked on a
# contact sheet) plus a 2-frame flash cut at frame 1176 that its 15-frame minimum scene
# length hides (FBI screen, frames 1174-1175).
GOLDENEYE_FLASH_CUT = 1176 * 1001 / 24000
# bikes.mp4 (25 fps): five hard cuts, frames 30, 76, 137, 187, 242.
BIKES_CUTS = [30 / 25, 76 / 25, 137 / 25, 187 / 25, 242 / 25]

# Published tempi from librosa's own documentation are not used; these reference values
# were cross-checked by a kick-band onset interval count (choice) and agree with
# librosa 1.0's beat_track (see the doc for the method and its limits).
REFERENCE_BPM = {"choice.ogg": 136.0, "vibe_ace.hq.ogg": 129.2, "nutcracker.ogg": 107.7}

# libri1.ogg = LibriSpeech 5703-47212-0000. Text from the LibriSpeech transcript; cue
# times are the speech runs between pauses found with silencedetect (-35 dB, 0.15 s),
# so they are phrase-accurate, not forced-aligned.
TALK_CUES: list[tuple[float, float, str]] = [
    (0.330, 2.875, "With her white paint and her scarlet smokestack"),
    (3.100, 4.515, "the Inverashiel,"),
    (4.797, 8.076, "one of the two small steamers that during the summer months"),
    (8.303, 9.752, "plied up and down the loch"),
    (10.227, 14.676, "and incidentally carried on communication between Inverashiel and "
                     "Crianan."),
]


def golden_cuts(samples: Path, stem: str, nominal_fps: Fraction) -> list[float]:
    """PySceneDetect golden cut frames as seconds (frame numbers on the nominal grid)."""
    frames = json.loads((samples / f"{stem}.cuts.json").read_text())["cuts"]
    return [float(f / nominal_fps) for f in frames]


def match(detected: list[float], reference: list[float], tol: float
          ) -> tuple[int, int, int, list[float]]:
    """Greedy one-to-one matching: (true positives, false positives, misses, errors)."""
    used: set[int] = set()
    errors: list[float] = []
    for ref in reference:
        best = None
        for j, det in enumerate(detected):
            if j in used or abs(det - ref) > tol:
                continue
            if best is None or abs(det - ref) < abs(detected[best] - ref):
                best = j
        if best is not None:
            used.add(best)
            errors.append(detected[best] - ref)
    tp = len(errors)
    return tp, len(detected) - tp, len(reference) - tp, errors


def make_talk(samples: Path, out_dir: Path) -> Path:
    """Real speech over real footage: vtest.avi picture + libri1.ogg, with a sidecar .srt."""
    out = out_dir / "talk.mp4"
    subprocess.run(
        ["ffmpeg", "-hide_banner", "-v", "error", "-y", "-i", str(samples / "vtest.avi"),
         "-i", str(samples / "libri1.ogg"), "-map", "0:v", "-map", "1:a", "-t", "14.84",
         "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac",
         "-ar", "48000", "-ac", "2", str(out)], check=True)
    from tests.media_factory import write_srt

    write_srt(out.with_suffix(".srt"), TALK_CUES)
    return out
