"""Export an edit plan to an NLE through OpenTimelineIO.

Tracks: V1 (primary picture), V2 (cutaways), A1 (V1 source sound), A2 (music).
A plan crossfade (incoming clip overlaps the previous one by ``d``) becomes an OTIO
transition centred on a cut at the middle of the overlap, which is how NLEs model it.

What each format keeps (asserted by tests/integration/test_export.py):

- ``otio``: everything.
- ``fcp_xml`` (Premiere, Resolve): all tracks, transitions and clip speed. The OTIO FCP 7
  writer drops effects, so speed is added afterwards the way Premiere writes it: a
  ``Time Remap`` filter (``effectid`` ``timeremap``, ``speed`` in percent, ``variablespeed``
  0) on the clipitem, whose ``in``/``out`` are then in retimed frames (source media frame
  ``in * speed``; see :func:`_write_fcp7`). Each clip carries an ``ave_clip=plan/clip``
  comment so re-imports match by id.
- ``fcpx_xml`` (Final Cut): all tracks; transitions and clip speed are dropped by the writer.
  NTSC rates are written with rational frame durations (``1001/30000s``); rates Final Cut's
  OTIO writer has no format for (e.g. 12.5, 48) are refused.
- ``edl``: V1 only. Written by :func:`_write_edl`, not the OTIO adapter, because that adapter
  emits wrong source-out times for speed changes and attaches the outgoing clip's speed and
  media path to the dissolve event. EDL dissolves start at the incoming clip's first
  frame, so EDL keeps the plan's own clip geometry instead of the centred cut. The header
  says ``FCM: DROP FRAME`` at 29.97/59.94 and ``FCM: NON-DROP FRAME`` otherwise.

NTSC rates (29.97 etc., carried rounded in the plan) are snapped to the exact 1000/1001
rate first so every format puts frames on the grid the NLE uses.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from pathlib import Path

from ai_video_editor.domain.models import MediaAsset
from ai_video_editor.domain.plan import EditPlan, PlanClip, Track
from ai_video_editor.errors import EditorError, PlanValidationError
from ai_video_editor.media.timebase import is_ntsc
from ai_video_editor.planning.validation import SAFE_PLAN_ID, validate_plan
from ai_video_editor.timeline.adapters import (
    FCP_TIME_REMAP,
    FCPX_RATES,
    exact_rate,
    rescale_fcpx_times,
)
from ai_video_editor.timeline.importer import parse_timecode
from ai_video_editor.workspace import Workspace

EXPORT_FORMATS = {"otio": ("otio_json", ".otio"), "fcp_xml": ("fcp_xml", ".xml"),
                  "fcpx_xml": ("fcpx_xml", ".fcpxml"), "edl": ("cmx_3600", ".edl")}

# fmt -> (NLEs that import it, what it keeps); mirrors docs/adr/0001-timeline-interchange.md.
# EDL has no dip to black: it is written as a dissolve with this comment so a re-import of the
# file (feedback.diff) can tell the two apart.
EDL_DIP_MARKER = "DIP TO BLACK"
FORMAT_INFO = {
    "otio": ("DaVinci Resolve 18.5+ (File > Import > Timeline)", "all tracks, transitions, speed"),
    "fcp_xml": ("Premiere Pro, DaVinci Resolve (FCP 7 XML)",
                "all tracks, transitions, speed (Time Remap)"),
    "fcpx_xml": ("Final Cut Pro", "all tracks; transitions and clip speed are dropped"),
    "edl": ("any NLE (CMX 3600)", "V1 only; dissolves only; speed kept as M2"),
}


def build_otio(ws: Workspace, plan: EditPlan, *, fps: float | None = None,
               time_rate: float | None = None, retimed_source: bool = False):
    """Build the OTIO timeline for ``plan`` on a whole-frame grid.

    Every position is converted to integer frames once and V1 is laid out from cut
    boundaries, so rounding can never open gaps or let the clips drift against each other.
    ``time_rate`` labels those frame counts with another rate (see :func:`_write_fcpx`).
    ``retimed_source`` puts the source start of a sped clip in retimed frames (media
    offset / speed) instead of media frames, as FCP 7 XML expects (see :func:`_write_fcp7`).
    """
    import opentimelineio as otio
    from opentimelineio.opentime import RationalTime, TimeRange

    rate = exact_rate(fps or plan.output.fps)
    label = time_rate or rate
    assets = {a.id: a for a in ws.repo.list(
        MediaAsset, id=sorted({c.media_asset_id for c in plan.clips}))}

    def fr(seconds: float) -> int:
        # Half-up (not banker's) so x.5-frame positions round the same way everywhere.
        return math.floor(seconds * rate + 0.5 + 1e-9)

    def rt(frames: float) -> RationalTime:
        return RationalTime(frames, label)

    def media_ref(asset: MediaAsset):
        offset = parse_timecode(asset.start_timecode, asset.fps) or 0.0
        return otio.schema.ExternalReference(
            target_url=Path(asset.path).as_uri(),
            available_range=TimeRange(rt(fr(offset)), rt(fr(asset.duration_seconds or 0.0))),
        ), offset

    def make_clip(c: PlanClip, track: str, src_shift: int, frames: int):
        """``src_shift`` timeline frames trimmed off the head; ``frames`` = clip duration."""
        asset = assets[c.media_asset_id]
        ref, offset = media_ref(asset)
        if retimed_source and abs(c.speed - 1.0) > 1e-6:
            # Retimed frames advance one per timeline frame, so the head trim adds as is.
            start = fr(offset) + fr(c.source_start_seconds / c.speed) + src_shift
        else:
            start = fr(offset + c.source_start_seconds) + round(src_shift * c.speed)
        clip = otio.schema.Clip(name=asset.filename, media_reference=ref,
                                source_range=TimeRange(rt(start), rt(frames)))
        if abs(c.speed - 1.0) > 1e-6:
            clip.effects.append(otio.schema.LinearTimeWarp(time_scalar=c.speed))
        # The track name keeps the audio twin of a V1 clip from serialising identically to
        # it: the FCP 7 writer would otherwise emit it as a dangling reference.
        clip.metadata["ai_video_editor"] = {"clip_id": c.id, "plan_id": plan.id,
                                            "track": track, "rationale": c.rationale or ""}
        # FCP 7 XML drops our metadata but keeps clip comments, which lets a re-import match
        # clips by id rather than by source overlap (feedback.diff parses this pattern).
        clip.metadata["fcp_xml"] = {"comments": {"mastercomment1": f"ave_clip={plan.id}/{c.id}"}}
        return clip

    timeline = otio.schema.Timeline(name=f"{plan.id} draft")
    v1 = otio.schema.Track(name="V1", kind=otio.schema.TrackKind.Video)
    a1 = otio.schema.Track(name="A1", kind=otio.schema.TrackKind.Audio)
    primary = plan.track_clips(Track.V1)
    # Cut boundary in front of each clip. A crossfade overlap [S, S+n) becomes a cut at its
    # midpoint with the transition centred on it; a dip to black stays on the plan's cut.
    starts = [fr(c.timeline_start_seconds) for c in primary]
    span = [(0, 0)] * len(primary)  # (frames before the cut, frames after) per transition
    bounds = list(starts)
    for i, clip in enumerate(primary):
        trans = clip.transition_in
        n = fr(trans.duration_seconds) if i and trans.type != "cut" else 0
        if n > 0:
            span[i] = (n // 2, n - n // 2)
            if trans.type == "crossfade":
                bounds[i] = starts[i] + n // 2
    if primary:
        bounds.append(fr(primary[-1].timeline_end_seconds))
    for i, clip in enumerate(primary):
        frames = bounds[i + 1] - bounds[i]
        shift = bounds[i] - starts[i]
        before, after = span[i]
        if before + after:
            name = "Cross Dissolve" if clip.transition_in.type == "crossfade" else "Dip to Black"
            v1.append(otio.schema.Transition(
                name=name, transition_type=otio.schema.TransitionTypes.SMPTE_Dissolve,
                in_offset=rt(before), out_offset=rt(after)))
        v1.append(make_clip(clip, "V1", shift, frames))
        if clip.use_source_audio and assets[clip.media_asset_id].has_audio:
            a1.append(make_clip(clip, "A1", shift, frames))
        else:
            a1.append(otio.schema.Gap(source_range=TimeRange(rt(0), rt(frames))))
    timeline.tracks.append(v1)

    def placed_track(name: str, kind: str, clips: list[PlanClip]):
        track = otio.schema.Track(name=name, kind=kind)
        cursor = 0
        for c in clips:
            at = fr(c.timeline_start_seconds)
            frames = fr(c.timeline_end_seconds) - at
            if at > cursor:
                track.append(otio.schema.Gap(source_range=TimeRange(rt(0), rt(at - cursor))))
            track.append(make_clip(c, name, 0, frames))
            cursor = at + frames
        return track

    overlays = plan.track_clips(Track.V2)
    if overlays:
        timeline.tracks.append(placed_track("V2", otio.schema.TrackKind.Video, overlays))
    timeline.tracks.append(a1)
    music = plan.track_clips(Track.M1)
    if music:
        timeline.tracks.append(placed_track("A2", otio.schema.TrackKind.Audio, music))
    return timeline


def _edl_reel(asset: MediaAsset) -> str:
    stem = "".join(ch for ch in Path(asset.filename).stem.upper() if ch.isalnum())
    return (stem or "AX")[:8]


def _write_edl(ws: Workspace, plan: EditPlan, path: Path) -> None:
    """CMX 3600 EDL of V1 on the plan's own geometry (see module docstring)."""
    from opentimelineio.opentime import RationalTime

    rate = exact_rate(plan.output.fps)
    primary = plan.track_clips(Track.V1)
    assets = {a.id: a for a in ws.repo.list(
        MediaAsset, id=sorted({c.media_asset_id for c in primary}))}

    def fr(seconds: float) -> int:
        return math.floor(seconds * rate + 0.5 + 1e-9)

    def tc(frames: int) -> str:
        return RationalTime(frames, rate).to_timecode(rate)

    # OTIO writes drop-frame timecode at 29.97/59.94 (';'); say so for readers that ask.
    fcm = "DROP FRAME" if is_ntsc(rate) and round(rate) in (30, 60) else "NON-DROP FRAME"
    lines = [f"TITLE: {plan.id} draft", f"FCM: {fcm}", ""]
    for i, clip in enumerate(primary):
        asset = assets[clip.media_asset_id]
        reel = _edl_reel(asset)
        offset = parse_timecode(asset.start_timecode, asset.fps) or 0.0
        rec_in, rec_out = fr(clip.timeline_start_seconds), fr(clip.timeline_end_seconds)
        if i + 1 < len(primary):
            # A clip ends where the next one's dissolve begins; the rest of it is implied.
            rec_out = min(rec_out, fr(primary[i + 1].timeline_start_seconds))
        src_in = fr(offset + clip.source_start_seconds)
        src_out = src_in + round((rec_out - rec_in) * clip.speed)
        trans = clip.transition_in
        n = fr(trans.duration_seconds) if i and trans.type != "cut" else 0
        number = f"{i + 1:03d}"
        if n:
            # CMX dissolve: a zero-length cut on the outgoing reel, then a D event for the
            # incoming clip that runs from the start of the dissolve.
            prev = primary[i - 1]
            prev_asset = assets[prev.media_asset_id]
            prev_off = parse_timecode(prev_asset.start_timecode, prev_asset.fps) or 0.0
            prev_src = fr(prev_off + prev.source_start_seconds) + round(
                (rec_in - fr(prev.timeline_start_seconds)) * prev.speed)
            lines.append(f"{number}  {_edl_reel(prev_asset):<8} V     C        "
                         f"{tc(prev_src)} {tc(prev_src)} {tc(rec_in)} {tc(rec_in)}")
            lines.append(f"{number}  {reel:<8} V     D {n:03d}    "
                         f"{tc(src_in)} {tc(src_out)} {tc(rec_in)} {tc(rec_out)}")
        else:
            lines.append(f"{number}  {reel:<8} V     C        "
                         f"{tc(src_in)} {tc(src_out)} {tc(rec_in)} {tc(rec_out)}")
        if abs(clip.speed - 1.0) > 1e-6:
            # Three decimals keep NTSC speeds exact (48.0/23.976 would read as 2.002x); the
            # reader only accepts ':' in the M2 timecode, so drop-frame ';' is spelled ':'.
            lines.append(f"M2   {reel:<8}\t\t{rate * clip.speed:.3f}\t\t\t"
                         f"{tc(src_in).replace(';', ':')}")
        lines.append(f"* FROM CLIP NAME:  {asset.filename}")
        # The reader takes the incoming clip's media from FROM CLIP on a dissolve event.
        lines.append(f"* FROM CLIP: {Path(asset.path).as_uri()}")
        if n and trans.type == "dip_to_black":
            lines.append(f"* {EDL_DIP_MARKER} (written as a dissolve; EDL has no dip)")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_fcpx(ws: Workspace, plan: EditPlan, path: Path) -> None:
    """FCPXML through OTIO, at NTSC rates too (the adapter only knows integer rates).

    NTSC frames are laid out on the exact grid but labelled with the integer rate, which
    the writer handles; every written time is then scaled by 1001/1000 and the formats get
    the rational frame duration, which puts each time exactly on the NTSC frame grid.
    """
    import opentimelineio as otio

    rate = exact_rate(plan.output.fps)
    nominal = round(rate)
    if nominal not in FCPX_RATES or not (rate == nominal or is_ntsc(rate)):
        raise EditorError(f"fcpx_xml cannot carry {plan.output.fps:g} fps (Final Cut formats: "
                          "23.976, 24, 25, 29.97, 30, 50, 59.94, 60); export otio or fcp_xml")
    if rate == nominal:
        otio.adapters.write_to_file(build_otio(ws, plan), str(path), adapter_name="fcpx_xml")
        return
    xml = otio.adapters.write_to_string(build_otio(ws, plan, time_rate=nominal),
                                        adapter_name="fcpx_xml")
    xml = rescale_fcpx_times(xml, Fraction(1001, 1000))
    xml = re.sub(r'frameDuration="[^"]*"', f'frameDuration="1001/{nominal * 1000}s"', xml)
    path.write_text(xml, encoding="utf-8")


def _speed_percent(speed: float) -> str:
    return f"{speed * 100:.4f}".rstrip("0").rstrip(".")


def _time_remap_filter(speed: float, mediatype: str):
    """A ``<filter>`` holding Premiere's constant-speed ``Time Remap`` effect."""
    import xml.etree.ElementTree as ET

    filt = ET.Element("filter")
    effect = ET.SubElement(filt, "effect")
    for tag, text in (("name", "Time Remap"), ("effectid", FCP_TIME_REMAP),
                      ("effectcategory", "motion"), ("effecttype", "motion"),
                      ("mediatype", mediatype)):
        ET.SubElement(effect, tag).text = text
    for pid, value, bounds in (("variablespeed", "0", ("0", "1")),
                               ("speed", _speed_percent(speed), ("-100000", "100000")),
                               ("reverse", "FALSE", None), ("frameblending", "FALSE", None)):
        param = ET.SubElement(effect, "parameter", authoringApp="PremierePro")
        ET.SubElement(param, "parameterid").text = pid
        ET.SubElement(param, "name").text = pid
        if bounds:
            ET.SubElement(param, "valuemin").text = bounds[0]
            ET.SubElement(param, "valuemax").text = bounds[1]
        ET.SubElement(param, "value").text = value
    return filt


def add_time_remaps(xml: str, speeds: dict[str, float]) -> str:
    """Add a ``Time Remap`` filter to every clipitem whose ``ave_clip`` comment is in
    ``speeds`` (``plan/clip`` -> speed), on video and audio tracks alike."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml)
    for kind in ("video", "audio"):
        for item in root.iterfind(f".//sequence/media/{kind}/track/clipitem"):
            comment = item.findtext("comments/mastercomment1") or ""
            speed = speeds.get(comment.removeprefix("ave_clip="))
            if speed is not None:
                item.append(_time_remap_filter(speed, kind))
    ET.indent(root, space="    ")
    head = xml[:xml.index("?>") + 2] + "\n" if xml.startswith("<?xml") else ""
    return head + ET.tostring(root, encoding="unicode") + "\n"


def _write_fcp7(ws: Workspace, plan: EditPlan, path: Path) -> None:
    """FCP 7 XML through OTIO, with clip speed added as Premiere writes it.

    Premiere and Resolve read a sped clip's ``in``/``out`` in retimed frames (one per
    timeline frame, media frame = ``in * speed``) next to a ``timeremap`` filter, so sped
    clips are laid out with retimed source starts and the filter is added to the written
    XML. ``in`` is a whole retimed frame, so a sped clip's first source frame is within
    half a programme frame (``speed / 2`` source frames) of the plan's.
    """
    import opentimelineio as otio

    xml = otio.adapters.write_to_string(build_otio(ws, plan, retimed_source=True),
                                        adapter_name="fcp_xml")
    speeds = {f"{plan.id}/{c.id}": c.speed for c in plan.clips if abs(c.speed - 1.0) > 1e-6}
    path.write_text(add_time_remaps(xml, speeds) if speeds else xml, encoding="utf-8")


def _loss_warnings(plan: EditPlan, fmt: str) -> list[str]:
    """Plan features the chosen format cannot carry."""
    warnings: list[str] = []
    sped = [c.id for c in plan.clips if abs(c.speed - 1.0) > 1e-6]
    moves = [c.id for c in plan.track_clips(Track.V1)[1:] if c.transition_in.type != "cut"]
    if fmt == "fcpx_xml" and sped:
        warnings.append(f"{fmt} cannot carry clip speed; {len(sped)} clip(s) will play at 1x "
                        f"({', '.join(sped)})")
    if fmt == "fcpx_xml" and moves:
        warnings.append(f"fcpx_xml writer drops transitions; {len(moves)} become hard cuts")
    if fmt == "edl":
        if any(c.transition_in.type == "dip_to_black" for c in plan.clips):
            warnings.append("EDL has no dip to black; written as a dissolve")
        if any(c.gain_db or c.fade_in_seconds or c.fade_out_seconds for c in plan.clips):
            warnings.append("EDL carries no audio gain or fades")
    return warnings


def export_plan(ws: Workspace, plan: EditPlan, fmt: str, output: Path | None = None
                ) -> tuple[Path, list[str]]:
    import opentimelineio as otio

    if fmt not in EXPORT_FORMATS:
        raise EditorError(f"unknown export format '{fmt}'; use one of {sorted(EXPORT_FORMATS)}")
    adapter, suffix = EXPORT_FORMATS[fmt]
    if not SAFE_PLAN_ID.fullmatch(plan.id):
        # Checked before output_path(), which creates directories named after the id.
        raise PlanValidationError(f"plan id '{plan.id}' may only contain letters, digits, "
                                  "'_' and '-'")
    if not plan.track_clips(Track.V1):
        raise EditorError(f"plan {plan.id} has no V1 clips to export")
    # The same checks as a render (catalog assets, project roots, ranges, speeds, V1
    # layout), so an unknown asset or a malformed plan fails here with every reason
    # rather than as a KeyError half-way through writing.
    report = validate_plan(ws, plan)
    if not report.ok:
        raise PlanValidationError(f"plan {plan.id} is invalid: " + "; ".join(report.errors),
                                  report.errors)
    warnings = _loss_warnings(plan, fmt)
    path = ws.ensure_output_path(output or ws.output_path("exports", f"{plan.id}{suffix}"))
    path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "edl":
        dropped = [name for name, present in (
            ("V2", plan.track_clips(Track.V2)),
            ("A1", any(c.use_source_audio for c in plan.track_clips(Track.V1))),
            ("A2", plan.track_clips(Track.M1))) if present]
        if dropped:
            warnings.insert(0, f"EDL holds one video track; dropped {', '.join(dropped)}")
        _write_edl(ws, plan, path)
        return path, warnings
    if fmt == "fcpx_xml":
        _write_fcpx(ws, plan, path)
        return path, warnings
    if fmt == "fcp_xml":
        _write_fcp7(ws, plan, path)
        return path, warnings
    otio.adapters.write_to_file(build_otio(ws, plan), str(path), adapter_name=adapter)
    return path, warnings
