"""Synthetic stand-ins for real-media quirks, so regressions run in the default suite.

Each generator reproduces one property found in real sample media (see
docs/real-media-testing.md); none of these files are committed.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


def ffmpeg(*args: str) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *args], check=True)


def drum_pattern(bpm: float, seconds: float, sr: int = 22050, *, snare: float = 0.3,
                 hats: float = 0.15, seed: int = 0) -> np.ndarray:
    """Kick on beats 1 and 3, a lighter snare on 2 and 4, quiet off-beat hi-hats.

    The bar-level accent makes the autocorrelation peak at two beats stronger than at
    one beat: the shape that made the numpy tracker report half the tempo on real
    drum-and-bass and jazz tracks.
    """
    rng = np.random.default_rng(seed)
    y = np.zeros(int(seconds * sr))
    period = 60.0 / bpm
    t = np.arange(int(0.12 * sr)) / sr
    kick = np.sin(2 * np.pi * (55 + 90 * np.exp(-t * 40)) * t) * np.exp(-t * 25)
    snare_hit = rng.standard_normal(t.size) * np.exp(-t * 45) * snare
    hat_n = int(0.03 * sr)
    hat = rng.standard_normal(hat_n) * np.exp(-np.arange(hat_n) / sr * 150) * hats
    for k in range(int(seconds / period)):
        start = int(k * period * sr)
        hit = kick if k % 2 == 0 else snare_hit
        n = min(hit.size, y.size - start)
        y[start:start + n] += hit[:n]
        off = int((k + 0.5) * period * sr)
        n = min(hat.size, y.size - off)
        if n > 0 and hats:
            y[off:off + n] += hat[:n]
    return (0.5 * y / np.abs(y).max()).astype(np.float32)


def late_audio_video(path: Path, *, offset: float = 1.0, audio_seconds: float = 3.0,
                     video_seconds: float = 4.0, click_period: float = 0.5) -> Path:
    """Video from t=0, audio stream starting ``offset`` seconds later (camera files)."""
    ffmpeg("-f", "lavfi", "-i", f"testsrc2=s=160x120:r=25:d={video_seconds}",
           "-itsoffset", f"{offset}", "-f", "lavfi", "-i",
           f"aevalsrc='if(lt(mod(t,{click_period}),0.05),sin(2*PI*1000*t),0)'"
           f":s=48000:d={audio_seconds}",
           "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "ultrafast",
           "-c:a", "aac", str(path))
    return path


def short_audio_video(path: Path, *, video_seconds: float = 4.0,
                      audio_seconds: float = 2.0) -> Path:
    """Audio stream that stops before the video does (no -shortest)."""
    ffmpeg("-f", "lavfi", "-i", f"testsrc2=s=160x120:r=25:d={video_seconds}",
           "-f", "lavfi", "-i", f"sine=f=440:r=48000:d={audio_seconds}",
           "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-preset", "ultrafast",
           "-c:a", "aac", str(path))
    return path


def anamorphic_video(path: Path, seconds: float = 2.0) -> Path:
    """704x576 PAL frame with a 16:11 sample aspect ratio (displays as 1024x576)."""
    ffmpeg("-f", "lavfi", "-i", f"testsrc2=s=704x576:r=25:d={seconds}",
           "-vf", "setsar=16/11", "-c:v", "libx264", "-preset", "ultrafast",
           "-pix_fmt", "yuv420p", str(path))
    return path


def interlaced_cut_video(path: Path) -> Path:
    """Interlaced MPEG-2 (DV/HDV/broadcast style) with one hard cut at 2.0 s."""
    ffmpeg("-f", "lavfi", "-i", "color=c=red:s=720x480:r=30000/1001:d=2",
           "-f", "lavfi", "-i", "color=c=blue:s=720x480:r=30000/1001:d=2",
           "-filter_complex",
           "[0:v][1:v]concat=n=2:v=1:a=0,noise=alls=10:allf=t,setfield=tff[v]",
           "-map", "[v]", "-flags", "+ilme+ildct", "-c:v", "mpeg2video", "-b:v", "4M",
           str(path))
    return path


def long_gop_ts(path: Path, seconds: float = 4.0) -> Path:
    """MPEG-TS whose only keyframe is the first frame (long GOP, no seek index)."""
    ffmpeg("-f", "lavfi", "-i", f"testsrc2=s=160x120:r=25:d={seconds}",
           "-c:v", "libx264", "-preset", "ultrafast", "-g", "250", "-f", "mpegts", str(path))
    return path


def frozen_then_moving(path: Path, *, frozen: float = 3.0, moving: float = 3.0) -> Path:
    """A still (identical frames) followed by noisy, moving picture; with sound."""
    total = frozen + moving
    ffmpeg("-f", "lavfi", "-i", f"color=c=gray:s=320x240:r=25:d={frozen}",
           "-f", "lavfi", "-i", f"testsrc2=s=320x240:r=25:d={moving}",
           "-f", "lavfi", "-i", f"sine=f=440:r=48000:d={total}",
           "-filter_complex", "[0:v]format=yuv420p[a];[1:v]format=yuv420p[b];"
           "[a][b]concat=n=2:v=1:a=0[v]",
           "-map", "[v]", "-map", "2:a", "-c:v", "libx264", "-preset", "ultrafast",
           "-c:a", "aac", str(path))
    return path
