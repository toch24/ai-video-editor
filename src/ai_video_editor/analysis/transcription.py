"""Stage D: speech transcription behind a swappable interface.

Providers:
- ``sidecar``: reads an existing ``.srt``/``.vtt`` next to the media (subtitles exported
  from an NLE, camera, or a previous transcription). Works offline with no models, and
  is often the best source for films that already have subtitle files.
- ``faster_whisper``: local Whisper transcription (optional extra).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol

from ai_video_editor.config import Settings
from ai_video_editor.domain.common import new_id
from ai_video_editor.domain.models import MediaAsset, Transcript, TranscriptSegment, Word
from ai_video_editor.errors import ProviderError
from ai_video_editor.tools import has_package


class Transcriber(Protocol):
    name: str

    def model_id(self) -> str | None: ...

    def transcribe(self, path: Path, asset: MediaAsset) -> Transcript | None:
        """Return a transcript, or ``None`` when this provider has nothing for the file."""
        ...


_TS = re.compile(r"(?:(\d+):)?(\d{1,2}):(\d{2})[.,](\d{1,3})")


def _parse_ts(text: str) -> float:
    m = _TS.search(text)
    if not m:
        raise ValueError(f"bad timestamp: {text!r}")
    hours = int(m.group(1) or 0)
    frac = m.group(4).ljust(3, "0")
    return hours * 3600 + int(m.group(2)) * 60 + int(m.group(3)) + int(frac) / 1000.0


_TAG = re.compile(r"<[^>]+>|\{[^}]+\}")


def parse_subtitles(text: str) -> list[TranscriptSegment]:
    """Parse SRT or WebVTT cue text into transcript segments."""
    segments: list[TranscriptSegment] = []
    blocks = re.split(r"\r?\n\s*\r?\n", text.replace("﻿", ""))
    for block in blocks:
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        timing_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if timing_idx is None:
            continue
        start_txt, _, end_txt = lines[timing_idx].partition("-->")
        try:
            start, end = _parse_ts(start_txt), _parse_ts(end_txt)
        except ValueError:
            continue
        body = " ".join(_TAG.sub("", ln) for ln in lines[timing_idx + 1 :]).strip()
        if body and end > start:
            segments.append(TranscriptSegment(start=start, end=end, text=body))
    segments.sort(key=lambda s: s.start)
    return segments


def find_sidecar(path: Path) -> Path | None:
    candidates = []
    for ext in (".srt", ".vtt", ".SRT", ".VTT"):
        candidates.append(path.with_suffix(ext))
        candidates.append(path.with_name(path.name + ext))
    return next((c for c in candidates if c.is_file()), None)


class SidecarTranscriber:
    name = "sidecar"

    def model_id(self) -> str | None:
        return None

    def transcribe(self, path: Path, asset: MediaAsset) -> Transcript | None:
        sidecar = find_sidecar(path)
        if sidecar is None:
            return None
        segments = parse_subtitles(sidecar.read_text(encoding="utf-8", errors="replace"))
        return Transcript(
            id=new_id("tr"), media_asset_id=asset.id, provider=self.name,
            model=sidecar.name, segments=segments,
        )


class FasterWhisperTranscriber:
    name = "faster_whisper"

    def __init__(self, model: str, device: str, compute_type: str):
        self.model_name, self.device, self.compute_type = model, device, compute_type
        self._model = None

    def model_id(self) -> str | None:
        return f"faster-whisper/{self.model_name}"

    def _load(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as exc:  # pragma: no cover - optional dependency
                raise ProviderError("faster-whisper is not installed") from exc
            self._model = WhisperModel(
                self.model_name, device=self.device, compute_type=self.compute_type
            )
        return self._model

    def transcribe(self, path: Path, asset: MediaAsset) -> Transcript | None:
        model = self._load()
        raw_segments, info = model.transcribe(
            str(path), vad_filter=True, word_timestamps=True, beam_size=5
        )
        segments = []
        for seg in raw_segments:
            words = [
                Word(start=w.start, end=w.end, text=w.word.strip(), probability=w.probability)
                for w in (seg.words or [])
            ] or None
            segments.append(
                TranscriptSegment(
                    start=seg.start, end=seg.end, text=seg.text.strip(), words=words,
                    avg_logprob=seg.avg_logprob, no_speech_prob=seg.no_speech_prob,
                )
            )
        return Transcript(
            id=new_id("tr"), media_asset_id=asset.id, language=getattr(info, "language", None),
            provider=self.name, model=self.model_id(), segments=segments,
        )


def build_transcribers(settings: Settings) -> list[Transcriber]:
    """Providers to try in order. Sidecar files always win over a model."""
    choice = settings.transcriber
    sidecar = SidecarTranscriber()
    if choice == "none":
        return []
    if choice == "sidecar":
        return [sidecar]
    whisper_ok = has_package("faster_whisper")
    if choice == "faster_whisper":
        if not whisper_ok:
            raise ProviderError("transcriber 'faster_whisper' requested but it is not installed")
        return [sidecar, FasterWhisperTranscriber(
            settings.whisper_model, settings.whisper_device, settings.whisper_compute_type)]
    # auto
    out: list[Transcriber] = [sidecar]
    if whisper_ok:
        out.append(FasterWhisperTranscriber(
            settings.whisper_model, settings.whisper_device, settings.whisper_compute_type))
    return out
