"""Thin, safe wrappers around ffmpeg/ffprobe.

Commands are always built as argument lists from validated values and executed without
a shell. Nothing here accepts command text from a model.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ai_video_editor.errors import MediaError, ToolMissingError

# Resample anamorphic pictures to square pixels (width * sample aspect ratio), so a frame
# keeps its displayed shape; a no-op for square or unknown pixel aspect.
SQUARE_PIXELS = "scale=trunc(iw*sar/2)*2:ih,setsar=1"
# Pad a late start and gaps with silence so decoded audio follows the file's clock.
AUDIO_ON_FILE_TIMELINE = "aresample=async=1:min_hard_comp=0.100000:first_pts=0"


@dataclass(frozen=True)
class FFmpeg:
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"

    def require(self) -> None:
        for name in (self.ffmpeg_bin, self.ffprobe_bin):
            if shutil.which(name) is None:
                raise ToolMissingError(
                    f"'{name}' was not found on PATH. Install FFmpeg (https://ffmpeg.org) "
                    "or set AVE_FFMPEG / AVE_FFPROBE."
                )

    # ------------------------------------------------------------------ execution

    def run(
        self, args: Sequence[str], *, timeout: float | None = None, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        cmd = [self.ffmpeg_bin, "-hide_banner", "-nostdin", *args]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError as exc:
            raise ToolMissingError(f"'{self.ffmpeg_bin}' is not installed") from exc
        except subprocess.TimeoutExpired as exc:
            raise MediaError(f"ffmpeg timed out after {timeout}s") from exc
        if check and proc.returncode != 0:
            raise MediaError(f"ffmpeg failed ({proc.returncode}): {_tail(proc.stderr)}")
        return proc

    def probe(self, path: Path, *, timeout: float = 60.0) -> dict[str, Any]:
        cmd = [
            self.ffprobe_bin,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError as exc:
            raise ToolMissingError(f"'{self.ffprobe_bin}' is not installed") from exc
        except subprocess.TimeoutExpired as exc:
            raise MediaError(f"ffprobe timed out on {path.name}") from exc
        if proc.returncode != 0:
            raise MediaError(_tail(proc.stderr) or f"ffprobe could not read {path.name}")
        try:
            data: dict[str, Any] = json.loads(proc.stdout or "{}")
        except json.JSONDecodeError as exc:
            raise MediaError(f"ffprobe returned invalid JSON for {path.name}") from exc
        return data

    def video_packet_count(self, path: Path, *, timeout: float = 60.0) -> int:
        """Packets in the first video stream; 0 if there is none or the file is unreadable."""
        cmd = [self.ffprobe_bin, "-v", "error", "-count_packets", "-select_streams", "v:0",
               "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(path)]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        except FileNotFoundError as exc:
            raise ToolMissingError(f"'{self.ffprobe_bin}' is not installed") from exc
        except subprocess.TimeoutExpired as exc:
            raise MediaError(f"ffprobe timed out on {path.name}") from exc
        text = (proc.stdout or "").strip().splitlines()
        if proc.returncode != 0 or not text:
            return 0
        try:
            return int(text[0].strip().rstrip(","))
        except ValueError:
            return 0

    # ------------------------------------------------------------------ decoding

    def iter_gray_frames(
        self,
        path: Path,
        *,
        fps: float,
        width: int,
        height: int,
        start: float | None = None,
        duration: float | None = None,
    ) -> Iterator[np.ndarray]:
        """Stream downscaled 8-bit grayscale frames at a fixed sample rate."""
        yield from self._iter_frames(path, fps, width, height, "gray", 1, start, duration)

    def iter_rgb_frames(
        self,
        path: Path,
        *,
        fps: float,
        width: int,
        height: int,
        start: float | None = None,
        duration: float | None = None,
    ) -> Iterator[np.ndarray]:
        yield from self._iter_frames(path, fps, width, height, "rgb24", 3, start, duration)

    def _iter_frames(
        self,
        path: Path,
        fps: float,
        width: int,
        height: int,
        pix_fmt: str,
        channels: int,
        start: float | None,
        duration: float | None,
    ) -> Iterator[np.ndarray]:
        args = [self.ffmpeg_bin, "-hide_banner", "-nostdin", "-v", "error"]
        if start is not None:
            args += ["-ss", f"{start:.3f}"]
        if duration is not None:
            args += ["-t", f"{duration:.3f}"]
        args += [
            "-i",
            str(path),
            "-an",
            "-vf",
            f"fps={fps},scale={width}:{height}:flags=area",
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            "pipe:1",
        ]
        frame_bytes = width * height * channels
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None
        finished = False
        try:
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                frame = np.frombuffer(buf, dtype=np.uint8)
                yield frame.reshape((height, width) if channels == 1 else (height, width, 3))
            finished = True
        finally:
            _close_stream(proc, path, finished, "frame decode")

    def iter_audio_chunks(
        self,
        path: Path,
        *,
        sample_rate: int,
        chunk_seconds: float = 30.0,
        start: float | None = None,
        duration: float | None = None,
    ) -> Iterator[np.ndarray]:
        """Stream mono float32 PCM in chunks so long media never sits fully in memory.

        Sample 0 is file time 0 (or ``start``): an audio stream that starts after the
        video, or has gaps, is padded with silence (ffmpeg's ``-async 1`` behaviour), so
        silences, onsets and beats line up with the picture.
        """
        args = [self.ffmpeg_bin, "-hide_banner", "-nostdin", "-v", "error"]
        if start is not None:
            args += ["-ss", f"{start:.3f}"]
        if duration is not None:
            args += ["-t", f"{duration:.3f}"]
        args += [
            "-i",
            str(path),
            "-vn",
            "-af",
            AUDIO_ON_FILE_TIMELINE,
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ]
        chunk_bytes = int(sample_rate * chunk_seconds) * 4
        proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None
        finished = False
        try:
            while True:
                buf = proc.stdout.read(chunk_bytes)
                if not buf:
                    break
                usable = len(buf) - (len(buf) % 4)
                yield np.frombuffer(buf[:usable], dtype=np.float32)
            finished = True
        finally:
            _close_stream(proc, path, finished, "audio decode")

    def read_audio(
        self, path: Path, *, sample_rate: int, start: float | None = None,
        duration: float | None = None,
    ) -> np.ndarray:
        chunks = list(
            self.iter_audio_chunks(path, sample_rate=sample_rate, start=start, duration=duration)
        )
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    def extract_frame(self, path: Path, at_seconds: float, out: Path, *, width: int) -> Path:
        """One frame at ``at_seconds``, ``width`` wide at the picture's display aspect."""
        out.parent.mkdir(parents=True, exist_ok=True)
        at = f"{max(at_seconds, 0.0):.3f}"
        tail = ["-frames:v", "1", "-vf", f"{SQUARE_PIXELS},scale={width}:-2", "-q:v", "4",
                str(out)]
        out.unlink(missing_ok=True)
        # Fast input seek first. In a transport stream (.ts/.mts/.m2ts, no seek index) a
        # target inside the last GOP decodes nothing; then decode from the start instead.
        self.run(["-y", "-ss", at, "-i", str(path), *tail], check=False)
        if not out.exists() or out.stat().st_size == 0:
            self.run(["-y", "-i", str(path), "-ss", at, *tail])
        if not out.exists() or out.stat().st_size == 0:
            raise MediaError(f"no frame could be extracted from {path.name} at {at_seconds:.2f}s")
        return out


def _close_stream(proc: subprocess.Popen[bytes], path: Path, finished: bool, what: str) -> None:
    """Reap a decoder. A consumer that stops early is not an error: stop ffmpeg quietly."""
    assert proc.stdout is not None
    if not finished:
        proc.kill()
    proc.stdout.close()
    stderr = proc.stderr.read().decode(errors="replace") if proc.stderr else ""
    if proc.stderr:
        proc.stderr.close()
    code = proc.wait()
    if finished and code > 0:
        raise MediaError(f"{what} failed for {path.name}: {_tail(stderr)}")


def _tail(text: str, lines: int = 6) -> str:
    return "\n".join((text or "").strip().splitlines()[-lines:])


def parse_rate(value: str | None) -> float | None:
    """Parse an ffprobe rational like ``30000/1001``."""
    if not value or value in ("0/0", "N/A"):
        return None
    if "/" in value:
        num, _, den = value.partition("/")
        try:
            d = float(den)
            return float(num) / d if d else None
        except ValueError:
            return None
    try:
        return float(value)
    except ValueError:
        return None
