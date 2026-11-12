"""Stage E: audio features.

All assets with sound get a loudness curve and silence ranges (computed by streaming,
so feature-length media never sits in memory). Music and reference renders also get
tempo, beat and onset estimates. Beat/BPM values are noisy estimates, not ground truth;
the profile builder compares cut/beat alignment against chance before using it.
"""

from __future__ import annotations

import functools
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
# v2: audio decoded on the file timeline (late starts and gaps padded with silence).
LOUDNESS_METHOD = "rms-stream-v2"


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


N_MELS = 64
MEL_FMIN = 30.0
BEAT_METHOD = "numpy-dp-v2"
# Where an attack lands in the analysis window when its log-power flux peaks: about 73%
# of the way in (measured on clicks and drum hits, n_fft=2048 at 22.05 kHz), so frame k
# reports an attack at k * hop + ATTACK_POSITION * n_fft samples.
ATTACK_POSITION = 0.734


@functools.lru_cache(maxsize=8)
def _mel_filterbank(sr: int, n_fft: int, n_mels: int = N_MELS,
                    fmin: float = MEL_FMIN) -> np.ndarray:
    """Triangular mel filters (HTK mel scale), shape ``(n_mels, n_fft // 2 + 1)``."""
    def hz_to_mel(f: np.ndarray | float) -> np.ndarray:
        return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)

    edges = 700.0 * (10 ** (np.linspace(hz_to_mel(fmin), hz_to_mel(sr / 2), n_mels + 2)
                            / 2595.0) - 1.0)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    bank = np.zeros((n_mels, freqs.size))
    for i in range(n_mels):
        lo, mid, hi = edges[i], edges[i + 1], edges[i + 2]
        bank[i] = np.maximum(0.0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))
    return bank


def onset_envelope(
    y: np.ndarray, sr: int, n_fft: int = 2048, hop: int = 512, *, chunk_frames: int = 2048
) -> np.ndarray:
    """Spectral-flux onset strength on a log-power mel spectrogram (mean over bands).

    Log-power mel bands weigh a quiet hi-hat or snare almost as much as a loud kick, so
    beat-level pulses are not drowned by bar-level accents (the linear-magnitude flux
    used before made real drum tracks look half as fast). Frames are processed in blocks
    of ``chunk_frames`` so long music never builds one huge frame matrix.
    """
    if y.size < n_fft:
        y = np.pad(y, (0, n_fft - y.size))
    n_frames = 1 + (y.size - n_fft) // hop
    window = np.hanning(n_fft)
    bank = _mel_filterbank(sr, n_fft)
    mel_db = np.empty((n_frames, bank.shape[0]), dtype=np.float32)
    offsets = np.arange(n_fft)[None, :]
    for first in range(0, n_frames, max(1, chunk_frames)):
        last = min(n_frames, first + max(1, chunk_frames))
        frames = y[offsets + hop * np.arange(first, last)[:, None]] * window
        power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
        mel_db[first:last] = 10.0 * np.log10(np.maximum(power @ bank.T, 1e-10))
    mel_db = np.maximum(mel_db, float(np.max(mel_db)) - 80.0)  # 80 dB range, like librosa
    flux = np.maximum(np.diff(mel_db, axis=0), 0.0).mean(axis=1)
    env = np.concatenate([[0.0], flux]).astype(np.float64)
    std = env.std()
    return env / std if std > 0 else env


def estimate_tempo(
    env: np.ndarray, fps: float, min_bpm: float = 60.0, max_bpm: float = 200.0
) -> tuple[float | None, float]:
    """Global tempo from the onset autocorrelation, with Ellis's (2007) meter check.

    A pulse with period T also correlates at 2T, so the raw autocorrelation peak often
    sits on the bar-level pulse (half the tempo). Each candidate lag is therefore scored
    together with its duple (TPS2) or triple (TPS3) multiple, after a log-normal tempo
    prior centred on 120 BPM; the stronger meter decides.
    """
    if env.size < 8:
        return None, 0.0
    x = env - env.mean()
    n = 1 << int(np.ceil(np.log2(2 * x.size)))
    spec = np.fft.rfft(x, n)
    ac = np.fft.irfft(spec * np.conj(spec))[: x.size]
    if ac[0] <= 0:
        return None, 0.0
    ac = np.maximum(ac / ac[0], 0.0)
    min_lag = max(1, int(np.floor(60.0 * fps / max_bpm)))
    max_lag = min(x.size - 1, int(np.ceil(60.0 * fps / min_bpm)))
    if max_lag <= min_lag:
        return None, 0.0
    all_lags = np.arange(1, x.size)
    weighted = np.zeros(x.size + 1)
    weighted[1:x.size] = ac[1:] * np.exp(
        -0.5 * np.log2(60.0 * fps / all_lags / 120.0) ** 2)

    def at(idx: np.ndarray) -> np.ndarray:
        return weighted[np.clip(idx, 0, weighted.size - 1)]

    lags = np.arange(min_lag, max_lag + 1)
    tps2 = at(lags) + 0.5 * at(2 * lags) + 0.25 * (at(2 * lags - 1) + at(2 * lags + 1))
    tps3 = at(lags) + 0.33 * (at(3 * lags) + at(3 * lags - 1) + at(3 * lags + 1))
    score = tps2 if tps2.max() >= tps3.max() else tps3
    best = int(np.argmax(score))
    # Parabolic interpolation around the autocorrelation peak for sub-frame precision.
    lag = float(lags[best])
    if 0 < best < len(lags) - 1:
        a, b, c = ac[lags[best] - 1], ac[lags[best]], ac[lags[best] + 1]
        denom = a - 2 * b + c
        if denom != 0:
            lag += float(np.clip(0.5 * (a - c) / denom, -0.5, 0.5))
    return 60.0 * fps / lag, float(ac[lags[best]])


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
    hop, n_fft = 512, 2048
    env = onset_envelope(y, sr, n_fft=n_fft, hop=hop)
    fps = sr / hop
    bpm, _conf = estimate_tempo(env, fps)
    if bpm is None:
        return None, [], [], BEAT_METHOD
    beats = track_beats(env, fps, bpm)
    offset = ATTACK_POSITION * n_fft / sr
    beat_times = [round(float(b) / fps + offset, 4) for b in beats]
    onset_times = [round(float(o) + offset, 4) for o in pick_onsets(env, fps)]
    return bpm, beat_times, onset_times, BEAT_METHOD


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
    silences = silence_ranges(curve, HOP_SECONDS, threshold_db=threshold)
    notes: list[str] = []
    decoded = curve.size * HOP_SECONDS
    if asset.has_video and duration - decoded > max(2 * HOP_SECONDS, 0.25):
        # The audio stream stops before the picture does (camera files, edited exports):
        # past its end there is nothing to hear.
        tail_start = round(decoded, 3)
        if silences and silences[-1][1] >= tail_start - HOP_SECONDS:
            tail_start = silences.pop()[0]
        silences.append((tail_start, round(duration, 3)))
        notes.append(f"audio ends at {decoded:.2f}s, before the {duration:.2f}s picture; "
                     "the rest is treated as silent")
    features = AudioFeatures(
        id=new_id("aud"),
        media_asset_id=asset.id,
        method=LOUDNESS_METHOD,
        duration_seconds=duration,
        hop_seconds=HOP_SECONDS,
        mean_loudness_db=mean_db,
        peak_db=float(curve.max()) if curve.size else None,
        silence_ranges=silences,
        energy_curve_path=str(curve_path),
        notes=notes,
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
