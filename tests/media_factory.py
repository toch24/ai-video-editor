"""Generate tiny synthetic media with ffmpeg's lavfi sources for tests.

Nothing generated here is committed; every test builds its media in a temp directory.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

COLORS = ["red", "blue", "green", "yellow", "magenta", "cyan", "white", "orange"]


def _run(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-y", *args], check=True)


def make_video(
    path: Path,
    segments: list[tuple[str, float]],
    *,
    size: tuple[int, int] = (320, 180),
    fps: int = 25,
    audio: str | None = "tone",
    creation_time: str | None = None,
    timecode: str | None = None,
) -> Path:
    """A video made of solid-colour segments (each a distinct 'shot') with light noise.

    audio: None (no stream), "tone" (continuous sine), "silence", or "clicks:<bpm>".
    """
    w, h = size
    filters = []
    inputs: list[str] = []
    for i, (color, seconds) in enumerate(segments):
        inputs += ["-f", "lavfi", "-i", f"color=c={color}:s={w}x{h}:r={fps}:d={seconds}"]
        filters.append(f"[{i}:v]noise=alls=12:allf=t,format=yuv420p[v{i}]")
    total = sum(s for _, s in segments)
    concat_in = "".join(f"[v{i}]" for i in range(len(segments)))
    filters.append(f"{concat_in}concat=n={len(segments)}:v=1:a=0[vout]")
    args = [*inputs]
    maps = ["-map", "[vout]"]
    if audio is not None:
        idx = len(segments)
        if audio == "tone":
            src = f"sine=frequency=440:sample_rate=48000:duration={total}"
        elif audio == "silence":
            src = f"anullsrc=r=48000:cl=mono:d={total}"
        elif audio.startswith("clicks:"):
            period = 60.0 / float(audio.split(":", 1)[1])
            src = (
                f"aevalsrc='if(lt(mod(t,{period}),0.03),sin(2*PI*1200*t),0)'"
                f":s=48000:d={total}"
            )
        else:
            raise ValueError(audio)
        args += ["-f", "lavfi", "-i", src]
        maps += ["-map", f"{idx}:a"]
    args += ["-filter_complex", ";".join(filters), *maps, "-c:v", "libx264", "-preset",
             "ultrafast", "-pix_fmt", "yuv420p", "-r", str(fps)]
    if audio is not None:
        args += ["-c:a", "aac", "-b:a", "96k", "-shortest"]
    if creation_time:
        args += ["-metadata", f"creation_time={creation_time}"]
    if timecode:
        args += ["-timecode", timecode]
    args += [str(path)]
    _run(args)
    return path


def make_click_track(path: Path, bpm: float, seconds: float, sample_rate: int = 44100) -> Path:
    period = 60.0 / bpm
    _run([
        "-f", "lavfi", "-i",
        f"aevalsrc='if(lt(mod(t,{period}),0.03),sin(2*PI*1200*t)*0.9,0)':s={sample_rate}:d={seconds}",
        "-c:a", "pcm_s16le", str(path),
    ])
    return path


def make_tone(path: Path, seconds: float, freq: int = 330) -> Path:
    _run(["-f", "lavfi", "-i", f"sine=frequency={freq}:sample_rate=44100:duration={seconds}",
          "-c:a", "pcm_s16le", str(path)])
    return path


def write_srt(path: Path, cues: list[tuple[float, float, str]]) -> Path:
    def ts(t: float) -> str:
        ms = round(t * 1000)
        h, ms = divmod(ms, 3_600_000)
        m, ms = divmod(ms, 60_000)
        s, ms = divmod(ms, 1000)
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    blocks = [f"{i}\n{ts(a)} --> {ts(b)}\n{text}\n" for i, (a, b, text) in enumerate(cues, 1)]
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path
