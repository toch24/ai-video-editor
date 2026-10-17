"""Render a validated plan with FFmpeg.

Pipeline:
1. every V1/V2 clip becomes a normalized, frame-aligned intermediate (H.264 + PCM in
   Matroska), cached by a content key so re-rendering after an edit only redoes the
   clips that changed;
2. V1 intermediates are assembled in chunks (cuts via concat, crossfades via
   xfade/acrossfade, dips via fades) and the chunks joined losslessly;
3. a final pass lays V2 cutaways over the program, mixes and ducks the music bed,
   applies program fades, optional loudness normalization and burned-in captions.

Every command is an argument list built from validated plan values; nothing from a
model is ever passed to a shell.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from ai_video_editor.domain.models import MediaAsset
from ai_video_editor.domain.plan import EditPlan, PlanClip, Track
from ai_video_editor.errors import PlanValidationError, RenderError
from ai_video_editor.media.ffmpeg import AUDIO_ON_FILE_TIMELINE, SQUARE_PIXELS
from ai_video_editor.media.timebase import frame_index, frames_between
from ai_video_editor.planning.service import plan_profile
from ai_video_editor.planning.validation import render_limit_errors, validate_plan
from ai_video_editor.rendering.captions import build_cues, speech_ranges, write_srt
from ai_video_editor.workspace import Workspace

Quality = Literal["draft", "final"]
CHUNK_SIZE = 30
OVERLAYS_PER_PASS = 24
SAMPLE_RATE = 48000


@dataclass(frozen=True)
class RenderSettings:
    quality: Quality
    width: int
    height: int
    fps: float
    fit: str
    crf: int
    preset: str
    sample_rate: int = SAMPLE_RATE


@dataclass
class RenderResult:
    output: Path
    srt: Path | None
    settings: RenderSettings
    intermediates_reused: int = 0
    intermediates_rendered: int = 0
    log: list[str] = field(default_factory=list)


def _even(x: float) -> int:
    return max(16, int(round(x / 2)) * 2)


def render_settings(ws: Workspace, plan: EditPlan, quality: Quality) -> RenderSettings:
    out = plan.output
    width, height = out.width, out.height
    s = ws.settings
    if quality == "draft":
        scale = min(1.0, 960 / max(width, height))
        width, height = _even(width * scale), _even(height * scale)
        return RenderSettings(quality, width, height, out.fps, out.fit, s.draft_crf,
                              s.draft_preset)
    return RenderSettings(quality, width, height, out.fps, out.fit, s.render_crf, s.render_preset)


def frame_span(start: float, end: float, fps: float) -> int:
    """Frames a clip occupies when both its edges are rounded to the frame grid."""
    return max(1, frames_between(start, end, fps))


def atempo_chain(speed: float) -> str:
    """atempo accepts 0.5-2.0 per instance; chain instances for larger changes."""
    factors = []
    remaining = speed
    while remaining > 2.0 + 1e-9:
        factors.append(2.0)
        remaining /= 2.0
    while remaining < 0.5 - 1e-9:
        factors.append(0.5)
        remaining /= 0.5
    if abs(remaining - 1.0) > 1e-6:
        factors.append(remaining)
    return ",".join(f"atempo={f:.6g}" for f in factors)


def _scale_chain(rs: RenderSettings) -> str:
    """Fit the picture to the output; anamorphic sources go to square pixels first so
    the fit works on their display shape (a no-op for square or unknown SAR)."""
    w, h = rs.width, rs.height
    if rs.fit == "pad":
        return (f"{SQUARE_PIXELS},scale={w}:{h}:force_original_aspect_ratio=decrease,"
                f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=black,setsar=1")
    return (f"{SQUARE_PIXELS},scale={w}:{h}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},setsar=1")


def _escape(text: str, special: str) -> str:
    return "".join(f"\\{ch}" if ch in special else ch for ch in text)


def _escape_filter_path(path: Path) -> str:
    """A path as an unquoted filter option value.

    FFmpeg unescapes it twice: once when splitting the graph into filters and once when
    splitting the filter's options. Inside quotes a backslash is literal and ``'`` always
    ends the quote, so quoting cannot protect an apostrophe; backslash-escape instead.
    """
    return _escape(_escape(str(path), "\\':"), "\\'[],;")


def _concat_entry(path: Path) -> str:
    """A ``file`` line for the concat demuxer (quotes close, escape, reopen)."""
    text = path.as_posix()
    if "\n" in text or "\r" in text:
        raise RenderError(f"cannot list a path containing a line break: {text!r}")
    return "file '" + text.replace("'", "'\\''") + "'\n"


@dataclass(frozen=True)
class _Piece:
    """A frame window of one V1 intermediate, placed on the program frame grid."""

    clip: int  # index into the V1 clips
    clip_frames: int  # frames in the whole intermediate
    first: int  # first frame used
    last: int  # one past the last frame used
    transition: str  # how it joins the previous piece: cut, crossfade or dip_to_black
    transition_frames: int  # crossfade overlap or dip half-length

    @property
    def frames(self) -> int:
        return self.last - self.first


def _layout(v1: list[PlanClip], fps: float) -> list[_Piece]:
    """V1 clips as whole pieces whose transitions come from the plan's own frame grid.

    Clip edges snap to the grid once and every overlap is derived from those snapped
    edges, so rendered positions equal plan positions instead of drifting a fraction of
    a frame per crossfade.
    """
    pieces: list[_Piece] = []
    prev_end = 0
    for i, clip in enumerate(v1):
        start = frame_index(clip.timeline_start_seconds, fps)
        frames = frame_span(clip.timeline_start_seconds, clip.timeline_end_seconds, fps)
        trans, k = clip.transition_in.type, 0
        if i == 0:
            trans = "cut"
        elif trans == "crossfade":
            room = min(frames, pieces[-1].frames) - 1
            k = max(1, min(prev_end - start, room))
        elif trans == "dip_to_black":
            room = min(frames, pieces[-1].frames)
            k = max(1, min(frame_index(clip.transition_in.duration_seconds / 2, fps), room))
        pieces.append(_Piece(i, frames, 0, frames, trans, k))
        prev_end = start + frames
    return pieces


def _split_chunks(pieces: list[_Piece], size: int) -> list[list[_Piece]]:
    """Chunks of at most ``size`` clips (plus one carried tail), split at any transition.

    A chunk that ends at a crossfade or a dip stops where the transition begins; the next
    chunk opens with the tail of that clip, so the transition renders whole inside it.
    """
    chunks: list[list[_Piece]] = [[]]
    for piece in pieces:
        chunk = chunks[-1]
        if len(chunk) >= size:
            prev = chunk[-1]
            carry = 0 if piece.transition == "cut" else piece.transition_frames
            # The kept head must still hold the previous clip's own incoming transition.
            head_needs = (0 if len(chunk) == 1 or prev.transition == "cut"
                          else prev.transition_frames)
            if prev.frames - carry > head_needs:
                if carry:
                    chunk[-1] = _replace_window(prev, prev.first, prev.last - carry)
                    chunks.append([_replace_window(prev, prev.last - carry, prev.last, "cut")])
                else:
                    chunks.append([])
        chunks[-1].append(piece)
    return chunks


def _replace_window(p: _Piece, first: int, last: int, transition: str | None = None) -> _Piece:
    return _Piece(p.clip, p.clip_frames, first, last, transition or p.transition,
                  p.transition_frames)


class Renderer:
    def __init__(self, ws: Workspace):
        self.ws = ws
        self.ff = ws.ffmpeg

    # ------------------------------------------------------------------ public

    def render(self, plan: EditPlan, *, quality: Quality = "draft",
               output: Path | None = None) -> RenderResult:
        self.ff.require()
        report = validate_plan(self.ws, plan, profile=plan_profile(self.ws, plan))
        if not report.ok:
            raise PlanValidationError("refusing to render an invalid plan", report.errors)
        limits = render_limit_errors(plan)
        if limits:
            raise PlanValidationError("refusing to render: values FFmpeg cannot use", limits)
        rs = render_settings(self.ws, plan, quality)
        out = output or self.ws.output_path("renders", f"{plan.id}_{quality}.mp4")
        out = self.ws.ensure_output_path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        work = self.ws.cache_path("render", plan.id, quality, "x").parent
        work.mkdir(parents=True, exist_ok=True)
        assets = {a.id: a for a in self.ws.repo.list(
            MediaAsset, id=sorted({c.media_asset_id for c in plan.clips}))}
        result = RenderResult(output=out, srt=None, settings=rs)

        v1 = plan.track_clips(Track.V1)
        v1_files = [self._intermediate(c, assets[c.media_asset_id], rs, result, audio=True)
                    for c in v1]
        overlays = plan.track_clips(Track.V2)
        ov_files = [self._intermediate(c, assets[c.media_asset_id], rs, result, audio=False)
                    for c in overlays]
        program = self._assemble(v1, v1_files, rs, work, result)

        srt = None
        if plan.captions.enabled:
            cues = build_cues(speech_ranges(self.ws, plan),
                              max_chars=plan.captions.max_chars_per_line,
                              max_lines=plan.captions.max_lines)
            srt = write_srt(cues, out.with_suffix(".srt"))
            result.srt = srt
        self._finish(plan, program, overlays, ov_files, assets, rs, work, out,
                     burn=srt if plan.captions.burn_in else None, result=result)
        out.with_suffix(".plan.json").write_text(plan.model_dump_json(indent=2), encoding="utf-8")
        return result

    # ------------------------------------------------------------------ clips

    def _clip_key(self, clip: PlanClip, asset: MediaAsset, rs: RenderSettings, frames: int,
                  audio: bool) -> str:
        blob = json.dumps({
            "path": asset.path, "size": asset.size_bytes, "mtime": asset.mtime,
            "hash": asset.content_hash, "start": round(clip.source_start_seconds, 4),
            "speed": clip.speed, "frames": frames, "w": rs.width, "h": rs.height, "fps": rs.fps,
            "fit": rs.fit, "crf": rs.crf, "preset": rs.preset,
            # The stream layout, not just whether source sound is used: a V2 cutaway has no
            # audio stream while a muted V1 clip carries a silent one.
            "audio_stream": audio, "source_audio": audio and clip.use_source_audio and
            asset.has_audio, "gain": clip.gain_db, "v": 4,
        }, sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:20]

    def _intermediate(self, clip: PlanClip, asset: MediaAsset, rs: RenderSettings,
                      result: RenderResult, *, audio: bool) -> Path:
        frames = frame_span(clip.timeline_start_seconds, clip.timeline_end_seconds, rs.fps)
        duration = frames / rs.fps
        key = self._clip_key(clip, asset, rs, frames, audio)
        out = self.ws.cache_path("render", "clips", f"{key}.mkv")
        if out.exists() and out.stat().st_size > 0:
            result.intermediates_reused += 1
            return out
        src = self.ws.asset_file(asset)
        if not src.exists():
            raise RenderError(f"source media missing: {asset.path}")
        src_dur = duration * clip.speed + 2.0 / rs.fps
        tmp = out.with_suffix(".part.mkv")
        self.ff.run(self._intermediate_args(clip, asset, rs, src, tmp, src_dur, duration, frames,
                                            audio=audio, output_seek=False))
        if self.ff.video_packet_count(tmp) == 0:
            # Input seeking into the last GOP of a file without a seek index (MPEG-TS)
            # decodes nothing yet exits 0; decode from the start and trim instead.
            result.log.append(f"{clip.id}: input seek gave no frames; decoded from the start")
            self.ff.run(self._intermediate_args(clip, asset, rs, src, tmp, src_dur, duration,
                                                frames, audio=audio, output_seek=True))
            if self.ff.video_packet_count(tmp) == 0:
                tmp.unlink(missing_ok=True)
                raise RenderError(f"no frames could be decoded from {asset.filename} at "
                                  f"{clip.source_start_seconds:.2f}s (clip {clip.id})")
        tmp.replace(out)
        result.intermediates_rendered += 1
        return out

    @staticmethod
    def _intermediate_args(clip: PlanClip, asset: MediaAsset, rs: RenderSettings, src: Path,
                           tmp: Path, src_dur: float, duration: float, frames: int, *,
                           audio: bool, output_seek: bool) -> list[str]:
        """FFmpeg arguments for one intermediate.

        Normally the source is opened at the clip start (fast input seek). With
        ``output_seek`` it is decoded from the beginning and the clip is trimmed out in
        the filters, for files whose input seek decodes nothing. Source audio follows the
        file's clock (a late start or a gap is padded with silence), so it stays in sync
        with the picture.
        """
        start = clip.source_start_seconds
        if output_seek:
            args = ["-y", "-v", "error", "-t", f"{start + src_dur:.4f}", "-i", str(src)]
            vtrim, atrim = f"trim=start={start:.4f},", f"atrim=start={start:.4f},"
        else:
            args = ["-y", "-v", "error", "-ss", f"{start:.4f}", "-t", f"{src_dur:.4f}",
                    "-i", str(src)]
            vtrim = atrim = ""
        use_audio = audio and clip.use_source_audio and asset.has_audio
        if audio and not use_audio:
            args += ["-f", "lavfi", "-t", f"{duration:.4f}", "-i",
                     f"anullsrc=r={rs.sample_rate}:cl=stereo"]
        vf = (f"{vtrim}setpts=(PTS-STARTPTS)/{clip.speed:.6f},{_scale_chain(rs)},fps={rs.fps},"
              f"format=yuv420p,tpad=stop_mode=clone:stop_duration={duration:.4f}")
        args += ["-vf", vf, "-map", "0:v:0"]
        if use_audio:
            af = ",".join(p for p in [
                AUDIO_ON_FILE_TIMELINE, atrim and atrim + "asetpts=PTS-STARTPTS",
                atempo_chain(clip.speed), f"aresample={rs.sample_rate}",
                "aformat=sample_fmts=s16:channel_layouts=stereo",
                f"volume={clip.gain_db:.2f}dB", "apad"] if p)
            args += ["-af", af, "-map", "0:a:0"]
        elif audio:
            args += ["-map", "1:a:0"]
        args += ["-frames:v", str(frames), "-c:v", "libx264", "-preset", rs.preset,
                 "-crf", str(rs.crf), "-g", str(max(1, int(rs.fps * 2))),
                 "-r", f"{rs.fps}"]
        if audio:
            args += ["-c:a", "pcm_s16le", "-ar", str(rs.sample_rate), "-t", f"{duration:.4f}"]
        else:
            args += ["-an"]
        return [*args, str(tmp)]

    # ------------------------------------------------------------------ assembly

    def _assemble(self, v1: list[PlanClip], files: list[Path], rs: RenderSettings, work: Path,
                  result: RenderResult) -> Path:
        pieces = _layout(v1, rs.fps)
        chunks = _split_chunks(pieces, CHUNK_SIZE)
        chunk_files = []
        for n, chunk in enumerate(chunks):
            chunk_out = work / f"chunk_{n:03d}.mkv"
            self._render_chunk(chunk, [files[p.clip] for p in chunk], rs, chunk_out)
            chunk_files.append(chunk_out)
        program = work / "program.mkv"
        if len(chunk_files) == 1:
            shutil.copyfile(chunk_files[0], program)
        else:
            listing = work / "chunks.txt"
            listing.write_text("".join(_concat_entry(p) for p in chunk_files), encoding="utf-8")
            self.ff.run(["-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                         "-c", "copy", str(program)])
        result.log.append(f"assembled {len(v1)} clips in {len(chunk_files)} chunk(s)")
        return program

    def _render_chunk(self, pieces: list[_Piece], files: list[Path], rs: RenderSettings,
                      out: Path) -> None:
        graph: list[str] = []
        pending: list[tuple[str, str]] = []
        cur: tuple[str, str] | None = None
        length = 0  # frames
        label = 0

        def new(prefix: str) -> str:
            nonlocal label
            label += 1
            return f"[{prefix}{label}]"

        def sec(frames: int) -> str:
            return f"{frames / rs.fps:.6f}"

        def source(n: int) -> tuple[str, str]:
            p = pieces[n]
            if p.first == 0 and p.last == p.clip_frames:
                return f"[{n}:v]", f"[{n}:a]"
            v, a = new("v"), new("a")
            sa, sb = (round(f * rs.sample_rate / rs.fps) for f in (p.first, p.last))
            graph.append(f"[{n}:v]trim=start_frame={p.first}:end_frame={p.last},"
                         f"setpts=PTS-STARTPTS{v}")
            graph.append(f"[{n}:a]atrim=start_sample={sa}:end_sample={sb},"
                         f"asetpts=PTS-STARTPTS{a}")
            return v, a

        def flush() -> None:
            nonlocal cur, pending
            if not pending:
                return
            inputs = ([cur] if cur else []) + pending
            if len(inputs) == 1:
                cur = inputs[0]
            else:
                v, a = new("v"), new("a")
                joined = "".join(f"{x}{y}" for x, y in inputs)
                graph.append(f"{joined}concat=n={len(inputs)}:v=1:a=1{v}{a}")
                cur = (v, a)
            pending = []

        for n, piece in enumerate(pieces):
            src = source(n)
            if n == 0 or piece.transition == "cut":
                pending.append(src)
                length += piece.frames
                continue
            flush()
            assert cur is not None
            k = piece.transition_frames
            if piece.transition == "crossfade":
                v, a, x, y = new("v"), new("a"), new("v"), new("v")
                # xfade needs equal time bases; a concat output (1/1000000) meeting a clip
                # intermediate (1/1000) would otherwise fail to configure.
                graph.append(f"{cur[0]}settb=AVTB{x}")
                graph.append(f"{src[0]}settb=AVTB{y}")
                graph.append(f"{x}{y}xfade=transition=fade:duration={sec(k)}:"
                             f"offset={sec(length - k)}{v}")
                graph.append(f"{cur[1]}{src[1]}acrossfade=d={sec(k)}:c1=tri:c2=tri{a}")
                cur = (v, a)
                length += piece.frames - k
            else:  # dip to black: fade out, fade in, no overlap
                vo, vi, ao, ai, v, a = (new("v"), new("v"), new("a"), new("a"), new("v"),
                                        new("a"))
                graph.append(f"{cur[0]}fade=t=out:st={sec(length - k)}:d={sec(k)}{vo}")
                graph.append(f"{src[0]}fade=t=in:st=0:d={sec(k)}{vi}")
                graph.append(f"{cur[1]}afade=t=out:st={sec(length - k)}:d={sec(k)}{ao}")
                graph.append(f"{src[1]}afade=t=in:st=0:d={sec(k)}{ai}")
                graph.append(f"{vo}{ao}{vi}{ai}concat=n=2:v=1:a=1{v}{a}")
                cur = (v, a)
                length += piece.frames
        flush()
        assert cur is not None
        if not graph:  # a single whole clip: no re-encode needed
            self.ff.run(["-y", "-v", "error", "-i", str(files[0]), "-c", "copy", str(out)])
            return
        args = ["-y", "-v", "error"]
        for f in files:
            args += ["-i", str(f)]
        script = out.with_suffix(".filter.txt")
        script.write_text(";\n".join(graph), encoding="utf-8")
        args += ["-filter_complex_script", str(script), "-map", cur[0], "-map", cur[1],
                 "-c:v", "libx264", "-preset", rs.preset, "-crf", str(rs.crf), "-r", f"{rs.fps}",
                 "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-ar", str(rs.sample_rate),
                 "-frames:v", str(length), "-t", sec(length), str(out)]
        self.ff.run(args)

    # ------------------------------------------------------------------ final pass

    def _duck_expression(self, plan: EditPlan, length: float) -> str | None:
        if not plan.duck_music_under_speech:
            return None
        ranges = [(a, b) for a, b, _ in speech_ranges(self.ws, plan)]
        if not ranges:
            return None
        ramp = 0.25
        merged: list[list[float]] = []
        for a, b in sorted(ranges):
            if merged and a <= merged[-1][1] + 2 * ramp + 0.1:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        gain = 10 ** (plan.music_duck_db / 20)
        terms = "+".join(
            f"clip((t-{a - ramp:.3f})/{ramp},0,1)*clip(({b + ramp:.3f}-t)/{ramp},0,1)"
            for a, b in merged if a < length
        )
        return f"1-{1 - gain:.4f}*({terms})" if terms else None

    def _finish(self, plan: EditPlan, program: Path, overlays: list[PlanClip],
                ov_files: list[Path], assets: dict[str, MediaAsset], rs: RenderSettings,
                work: Path, out: Path, *, burn: Path | None, result: RenderResult) -> None:
        length = frame_span(0.0, plan.program_duration, rs.fps) / rs.fps
        base = program
        # Very many cutaways: lay them in several video-only passes first.
        while len(overlays) > OVERLAYS_PER_PASS:
            batch, overlays = overlays[:OVERLAYS_PER_PASS], overlays[OVERLAYS_PER_PASS:]
            files, ov_files = ov_files[:OVERLAYS_PER_PASS], ov_files[OVERLAYS_PER_PASS:]
            nxt = work / f"overlay_pass_{len(result.log):03d}.mkv"
            graph = self._overlay_graph(batch, 1, rs)
            graph.append(f"[b{len(batch)}]null[vout]")
            script = nxt.with_suffix(".filter.txt")
            script.write_text(";\n".join(graph), encoding="utf-8")
            args = ["-y", "-v", "error", "-i", str(base)]
            for f in files:
                args += ["-i", str(f)]
            args += ["-filter_complex_script", str(script), "-map", "[vout]", "-map", "0:a",
                     "-c:v", "libx264", "-preset", rs.preset, "-crf", str(rs.crf),
                     "-c:a", "copy", str(nxt)]
            self.ff.run(args)
            base = nxt
            result.log.append(f"overlay pass with {len(batch)} cutaways")

        args = ["-y", "-v", "error", "-i", str(base)]
        for f in ov_files:
            args += ["-i", str(f)]
        graph = self._overlay_graph(overlays, 1, rs)
        vlabel = f"[b{len(overlays)}]"
        vchain = []
        if plan.output.fade_in_seconds > 0:
            vchain.append(f"fade=t=in:st=0:d={plan.output.fade_in_seconds:.3f}")
        if plan.output.fade_out_seconds > 0:
            vchain.append(f"fade=t=out:st={length - plan.output.fade_out_seconds:.3f}:"
                          f"d={plan.output.fade_out_seconds:.3f}")
        if burn is not None:
            vchain.append(f"subtitles=filename={_escape_filter_path(burn)}:"
                          "force_style='FontSize=18,Outline=2,Shadow=0,MarginV=30'")
        vchain.append("format=yuv420p")
        graph.append(f"{vlabel}{','.join(vchain)}[vout]")

        music = plan.track_clips(Track.M1)
        next_input = 1 + len(ov_files)
        mix_inputs = []
        for k, clip in enumerate(music):
            asset = assets[clip.media_asset_id]
            src = self.ws.asset_file(asset)
            args += ["-ss", f"{clip.source_start_seconds:.4f}",
                     "-t", f"{clip.source_duration + 0.1:.4f}", "-i", str(src)]
            delay = int(round(clip.timeline_start_seconds * 1000))
            parts = ["asetpts=PTS-STARTPTS", atempo_chain(clip.speed),
                     f"aresample={rs.sample_rate}",
                     "aformat=sample_fmts=fltp:channel_layouts=stereo",
                     f"atrim=0:{clip.timeline_duration:.4f}", f"volume={clip.gain_db:.2f}dB"]
            if clip.fade_in_seconds > 0:
                parts.append(f"afade=t=in:st=0:d={clip.fade_in_seconds:.3f}")
            if clip.fade_out_seconds > 0:
                parts.append(f"afade=t=out:st={clip.timeline_duration - clip.fade_out_seconds:.3f}"
                             f":d={clip.fade_out_seconds:.3f}")
            parts.append(f"adelay={delay}|{delay}")
            graph.append(f"[{next_input}:a]{','.join(p for p in parts if p)}[m{k}]")
            mix_inputs.append(f"[m{k}]")
            next_input += 1
        achain = "[0:a]aformat=sample_fmts=fltp:channel_layouts=stereo[prog]"
        graph.append(achain)
        if mix_inputs:
            bus = "[mbus]"
            if len(mix_inputs) > 1:
                graph.append(f"{''.join(mix_inputs)}amix=inputs={len(mix_inputs)}:normalize=0:"
                             f"duration=longest{bus}")
            else:
                graph.append(f"{mix_inputs[0]}anull{bus}")
            duck = self._duck_expression(plan, length)
            if duck:
                graph.append(f"{bus}volume=eval=frame:volume='{duck}'[mducked]")
                bus = "[mducked]"
            graph.append(f"[prog]{bus}amix=inputs=2:normalize=0:duration=first[mixed]")
            mixed = "[mixed]"
        else:
            mixed = "[prog]"
        post = []
        if plan.output.loudness_target_lufs is not None:
            post.append(f"loudnorm=I={plan.output.loudness_target_lufs:.1f}:TP=-1.5:LRA=11")
        if plan.output.fade_in_seconds > 0:
            post.append(f"afade=t=in:st=0:d={plan.output.fade_in_seconds:.3f}")
        if plan.output.fade_out_seconds > 0:
            post.append(f"afade=t=out:st={length - plan.output.fade_out_seconds:.3f}:"
                        f"d={plan.output.fade_out_seconds:.3f}")
        post += ["alimiter=limit=0.97:level=disabled", f"aresample={rs.sample_rate}"]
        graph.append(f"{mixed}{','.join(post)}[aout]")

        script = work / "final.filter.txt"
        script.write_text(";\n".join(graph), encoding="utf-8")
        tmp = out.with_suffix(".part.mp4")
        args += ["-filter_complex_script", str(script), "-map", "[vout]", "-map", "[aout]",
                 "-c:v", "libx264", "-preset", rs.preset, "-crf", str(rs.crf),
                 "-pix_fmt", "yuv420p", "-r", f"{rs.fps}", "-c:a", "aac", "-b:a", "192k",
                 "-ar", str(rs.sample_rate), "-t", f"{length:.4f}",
                 "-movflags", "+faststart", str(tmp)]
        self.ff.run(args)
        tmp.replace(out)
        result.log.append(f"final pass: {len(overlays)} cutaways, {len(music)} music clip(s)")

    @staticmethod
    def _overlay_graph(overlays: list[PlanClip], first_input: int, rs: RenderSettings
                       ) -> list[str]:
        graph = ["[0:v]null[b0]"]
        for k, clip in enumerate(overlays):
            start = frame_index(clip.timeline_start_seconds, rs.fps) / rs.fps
            end = start + frame_span(clip.timeline_start_seconds, clip.timeline_end_seconds,
                                     rs.fps) / rs.fps
            graph.append(f"[{first_input + k}:v]setpts=PTS-STARTPTS+{start:.4f}/TB[ov{k}]")
            graph.append(f"[b{k}][ov{k}]overlay=eof_action=pass:"
                         f"enable='between(t,{start:.4f},{end - 0.5 / rs.fps:.4f})'[b{k + 1}]")
        return graph
