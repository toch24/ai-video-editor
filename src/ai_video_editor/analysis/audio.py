"""Stage E: audio features.

All assets with sound get a loudness curve and silence ranges (computed by streaming,
so feature-length media never sits in memory). Music and reference renders also get
tempo, beat and onset estimates. Beat/BPM values are noisy estimates, not ground truth;
the profile builder compares cut/beat alignment against chance before using it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ai_video_editor.domain.common import new_id
from ai_video_editor.domain.models import AudioFeatures, MediaAsset
from ai_video_editor.media.ffmpeg import FFmpeg
from ai_video_editor.tools import has_package

LOUDNESS_SR = 16000
HOP_SECONDS = 0.1
BEAT_SR = 22050
MAX_BEAT_SECONDS = 20 * 60


def loudness_curve(
    ff: FFmpeg, path: Path, *, hop: float = HOP_SECONDS, sample_rate: int = LOUDNESS_SR
) -> np.ndarray:
    """Per-hop RMS level in dBFS, streamed in chunks."""
    hop_n = max(1, int(round(hop * sample_rate)))
    leftover = np.zeros(0, dtype=np.float32)
    values: list[np.ndarray] = []
    for chunk in ff.iter_audio_chunks(path, sample_rate=sample_rate):
        data = np.concatenate([leftover, chunk])
        whole = (len(data) // hop_n) * hop_n
        if whole:
            frames = data[:whole].reshape(-1, hop_n).astype(np.float64)
            values.append(np.sqrt(np.mean(frames**2, axis=1)))
        leftover = data[whole:]
    if leftover.size:
        values.append(np.array([np.sqrt(np.mean(leftover.astype(np.float64) ** 2))]))
    rms = np.concatenate(values) if values else np.zeros(0)
    return 20.0 * np.log10(np.maximum(rms, 1e-6))


def silence_ranges(
    curve_db: np.ndarray, hop: float, *, threshold_db: float, min_seconds: float = 0.5
) -> list[tuple[float, float]]:
    quiet = curve_db < threshold_db
    ranges: list[tuple[float, float]] = []
    start = None
    for i, q in enumerate(quiet):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) * hop >= min_seconds:
                ranges.append((round(start * hop, 3), round(i * hop, 3)))
            start = None
    if start is not None and (len(quiet) - start) * hop >= min_seconds:
        ranges.append((round(start * hop, 3), round(len(quiet) * hop, 3)))
    return ranges


# ---------------------------------------------------------------- built-in beat tracker


def onset_envelope(y: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """Spectral-flux onset strength (log magnitude, half-wave rectified)."""
    if y.size < n_fft:
        y = np.pad(y, (0, n_fft - y.size))
    n_frames = 1 + (y.size - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    frames = y[idx] * np.hanning(n_fft)[None, :]
    mag = np.log1p(10.0 * np.abs(np.fft.rfft(frames, axis=1)))
    flux = np.maximum(np.diff(mag, axis=0), 0.0).sum(axis=1)
    env = np.concatenate([[0.0], flux])
    # Remove slow trends so sustained loudness does not look like onsets.
    kernel = np.ones(16) / 16.0
    env = np.maximum(env - np.convolve(env, kernel, mode="same"), 0.0)
    std = env.std()
    return env / std if std > 0 else env


def estimate_tempo(
    env: np.ndarray, fps: float, min_bpm: float = 60.0, max_bpm: float = 200.0
) -> tuple[float | None, float]:
    if env.size < 8:
        return None, 0.0
    x = env - env.mean()
    n = 1 << int(np.ceil(np.log2(2 * x.size)))
    spec = np.fft.rfft(x, n)
    ac = np.fft.irfft(spec * np.conj(spec))[: x.size]
    if ac[0] <= 0:
        return None, 0.0
    ac = ac / ac[0]
    min_lag = max(1, int(np.floor(60.0 * fps / max_bpm)))
    max_lag = min(x.size - 1, int(np.ceil(60.0 * fps / min_bpm)))
    if max_lag <= min_lag:
        return None, 0.0
    lags = np.arange(min_lag, max_lag + 1)
    bpms = 60.0 * fps / lags
    prior = np.exp(-0.5 * (np.log2(bpms / 120.0) / 1.0) ** 2)
    weighted = ac[lags] * prior
    best = int(np.argmax(weighted))
    # Parabolic interpolation around the autocorrelation peak for sub-frame precision.
    lag = float(lags[best])
    if 0 < best < len(lags) - 1:
        a, b, c = ac[lags[best] - 1], ac[lags[best]], ac[lags[best] + 1]
        denom = a - 2 * b + c
        if denom != 0:
            lag += 0.5 * (a - c) / denom
    return 60.0 * fps / lag, float(max(ac[lags[best]], 0.0))


def track_beats(env: np.ndarray, fps: float, bpm: float, tightness: float = 100.0) -> np.ndarray:
    """Dynamic-programming beat tracker (Ellis 2007). Returns beat frame indices."""
    period = 60.0 * fps / bpm
    n = env.size
    score = env.astype(np.float64).copy()
    backlink = np.full(n, -1, dtype=np.int64)
    lo_off, hi_off = int(round(2 * period)), max(1, int(round(period / 2)))
    for t in range(n):
        lo, hi = max(0, t - lo_off), t - hi_off
        if hi <= lo:
            continue
        prev = np.arange(lo, hi + 1)
        cost = -tightness * np.log((t - prev) / period) ** 2
        cand = score[prev] + cost
        j = int(np.argmax(cand))
        score[t] = env[t] + cand[j]
        backlink[t] = prev[j]
    tail_start = max(0, n - int(round(period)) - 1)
    t = tail_start + int(np.argmax(score[tail_start:])) if n else -1
    chain: list[int] = []
    while t >= 0:
        chain.append(t)
        t = int(backlink[t])
    beats = np.array(sorted(chain), dtype=np.int64)
    # Drop beats in a silent lead-in/out where the envelope carries no evidence; beats
    # inside quiet passages stay, because the grid continues through them.
    active = np.nonzero(env > 0.5)[0]
    if beats.size and active.size:
        margin = period / 2
        beats = beats[(beats >= active[0] - margin) & (beats <= active[-1] + margin)]
    return beats


def pick_onsets(env: np.ndarray, fps: float, delta: float = 1.0) -> np.ndarray:
    if env.size < 3:
        return np.zeros(0)
    w = max(1, int(round(0.05 * fps)))
    padded = np.pad(env, w, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * w + 1)
    is_peak = (env >= windows.max(axis=1)) & (env > delta)
    peaks = np.nonzero(is_peak)[0]
    min_gap = max(1, int(round(0.08 * fps)))
    kept: list[int] = []
    for p in peaks:
        if not kept or p - kept[-1] >= min_gap:
            kept.append(int(p))
    return np.asarray(kept, dtype=np.float64) / fps


def beat_analysis(y: np.ndarray, sr: int) -> tuple[float | None, list[float], list[float], str]:
    """Return (tempo_bpm, beat_times, onset_times, method)."""
    if y.size < sr:  # less than a second of audio
        return None, [], [], "too-short"
    if has_package("librosa"):
        import librosa

        tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
        onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time")
        bpm = float(np.atleast_1d(tempo)[0]) if np.size(tempo) else None
        return (bpm or None), [float(b) for b in beats], [float(o) for o in onsets], "librosa"
    hop = 512
    env = onset_envelope(y, sr, hop=hop)
    fps = sr / hop
    bpm, _conf = estimate_tempo(env, fps)
    if bpm is None:
        return None, [], [], "numpy-dp-v1"
    beats = track_beats(env, fps, bpm)
    offset = 0.5 * 2048 / sr  # frame centre
    beat_times = [round(float(b) / fps + offset - 0.5 * hop / sr, 4) for b in beats]
    onset_times = [
        round(float(o) + offset - 0.5 * hop / sr, 4) for o in pick_onsets(env, fps)
    ]
    return bpm, beat_times, onset_times, "numpy-dp-v1"


def analyze_audio(
    ff: FFmpeg, path: Path, asset: MediaAsset, *, with_beats: bool, curve_path: Path
) -> AudioFeatures:
    curve = loudness_curve(ff, path)
    curve_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(curve_path, curve.astype(np.float32))
    duration = asset.duration_seconds or curve.size * HOP_SECONDS
    voiced = curve[curve > -70.0]
    mean_db = float(10 * np.log10(np.mean(10 ** (voiced / 10)))) if voiced.size else None
    threshold = max(-50.0, (mean_db if mean_db is not None else -50.0) - 25.0)
    features = AudioFeatures(
        id=new_id("aud"),
        media_asset_id=asset.id,
        method="rms-stream-v1",
        duration_seconds=duration,
        hop_seconds=HOP_SECONDS,
        mean_loudness_db=mean_db,
        peak_db=float(curve.max()) if curve.size else None,
        silence_ranges=silence_ranges(curve, HOP_SECONDS, threshold_db=threshold),
        energy_curve_path=str(curve_path),
    )
    if with_beats:
        # Container metadata can understate the real length (VBR MP3 without a header,
        # concatenated recordings), so trust what was actually decoded as well.
        guard = max(duration, curve.size * HOP_SECONDS)
        if guard > MAX_BEAT_SECONDS:
            features.notes.append(
                f"beat tracking skipped: {guard:.0f}s exceeds {MAX_BEAT_SECONDS}s"
            )
        else:
            y = ff.read_audio(path, sample_rate=BEAT_SR, duration=MAX_BEAT_SECONDS)
            bpm, beats, onsets, method = beat_analysis(y, BEAT_SR)
            features.tempo_bpm = bpm
            features.beat_times = beats
            features.onset_times = onsets
            features.method = f"{features.method}+{method}"
            features.notes.append("beat and tempo values are estimates")
    return features


def load_energy_curve(features: AudioFeatures) -> np.ndarray | None:
    if not features.energy_curve_path or not Path(features.energy_curve_path).exists():
        return None
    return np.load(features.energy_curve_path)
