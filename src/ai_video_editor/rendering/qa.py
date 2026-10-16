"""Quality checks on a rendered draft, written next to the output as JSON and Markdown."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from ai_video_editor.domain.plan import EditPlan, Track
from ai_video_editor.media.ffmpeg import parse_rate
from ai_video_editor.rendering.ffmpeg_renderer import RenderSettings
from ai_video_editor.workspace import Workspace

Status = Literal["pass", "warn", "fail"]


class Check(BaseModel):
    name: str
    status: Status
    detail: str


class QAReport(BaseModel):
    plan_id: str
    output: str
    checks: list[Check] = Field(default_factory=list)
    metrics: dict[str, float | None] = Field(default_factory=dict)
    silences: list[tuple[float, float]] = Field(default_factory=list)
    black_segments: list[tuple[float, float]] = Field(default_factory=list)

    @property
    def status(self) -> Status:
        statuses = {c.status for c in self.checks}
        return "fail" if "fail" in statuses else "warn" if "warn" in statuses else "pass"

    def add(self, name: str, status: Status, detail: str) -> None:
        self.checks.append(Check(name=name, status=status, detail=detail))

    def markdown(self) -> str:
        icon = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}
        lines = [f"# QA report for {self.plan_id}", "", f"Output: `{self.output}`",
                 f"Overall: **{icon[self.status]}**", "", "| Check | Status | Detail |",
                 "| --- | --- | --- |"]
        lines += [f"| {c.name} | {icon[c.status]} | {c.detail} |" for c in self.checks]
        if self.metrics:
            lines += ["", "Metrics: " + ", ".join(
                f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in self.metrics.items())]
        return "\n".join(lines) + "\n"


_SILENCE_START = re.compile(r"silence_start:\s*(-?[0-9.]+)")
_SILENCE_END = re.compile(r"silence_end:\s*([0-9.]+)")
_BLACK = re.compile(r"black_start:([0-9.]+)\s+black_end:([0-9.]+)")
_LUFS = re.compile(r"I:\s+(-?[0-9.]+|-inf)\s+LUFS")
_PEAK = re.compile(r"Peak:\s+(-?[0-9.]+|-inf)\s+dBFS")


def _intended_black(plan: EditPlan) -> list[tuple[float, float]]:
    zones = []
    if plan.output.fade_in_seconds:
        zones.append((0.0, plan.output.fade_in_seconds + 0.2))
    if plan.output.fade_out_seconds:
        end = plan.program_duration
        zones.append((end - plan.output.fade_out_seconds - 0.2, end + 1))
    for clip in plan.track_clips(Track.V1):
        if clip.transition_in.type == "dip_to_black":
            t = clip.timeline_start_seconds
            zones.append((t - clip.transition_in.duration_seconds, t +
                          clip.transition_in.duration_seconds))
    return zones


def run_qa(ws: Workspace, plan: EditPlan, output: Path, rs: RenderSettings) -> QAReport:
    report = QAReport(plan_id=plan.id, output=str(output))
    if not output.exists():
        report.add("render", "fail", "output file was not produced")
        return report
    try:
        probe = ws.ffmpeg.probe(output)
    except Exception as exc:  # recorded in the report
        report.add("readable", "fail", f"ffprobe failed: {exc}")
        return report
    streams = probe.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    report.add("video stream", "pass" if video else "fail",
               f"{video.get('codec_name')} {video.get('width')}x{video.get('height')}"
               if video else "missing")
    report.add("audio stream", "pass" if audio else "fail",
               f"{audio.get('codec_name')} {audio.get('sample_rate')} Hz" if audio else "missing")
    if video:
        size_ok = (video.get("width"), video.get("height")) == (rs.width, rs.height)
        report.add("resolution", "pass" if size_ok else "fail",
                   f"{video.get('width')}x{video.get('height')} (expected {rs.width}x{rs.height})")
        fps = parse_rate(video.get("avg_frame_rate"))
        report.metrics["fps"] = fps
        if fps is not None:
            report.add("frame rate", "pass" if abs(fps - rs.fps) < 0.01 else "warn",
                       f"{fps:.3f} (expected {rs.fps:.3f})")

    duration = float(probe.get("format", {}).get("duration") or 0.0)
    expected = plan.program_duration
    report.metrics["duration"] = duration
    report.metrics["expected_duration"] = expected
    tol = max(2.0 / rs.fps, 0.1)
    diff = abs(duration - expected)
    report.add("duration", "pass" if diff <= tol else "warn" if diff <= 0.5 else "fail",
               f"{duration:.3f}s vs plan {expected:.3f}s (Δ {diff:.3f}s)")
    within = abs(expected - plan.target_duration_seconds) <= plan.duration_tolerance_seconds
    report.add("target duration", "pass" if within else "warn",
               f"plan {expected:.2f}s, target {plan.target_duration_seconds:.2f}s "
               f"±{plan.duration_tolerance_seconds:.2f}s")

    proc = ws.ffmpeg.run(
        ["-v", "info", "-i", str(output),
         "-vf", "blackdetect=d=0.5:pix_th=0.10",
         "-af", "ebur128=peak=true,silencedetect=n=-50dB:d=2",
         "-f", "null", "-"], check=False)
    log = proc.stderr
    summary = log[log.rfind("Summary:"):] if "Summary:" in log else log
    lufs = _LUFS.search(summary)
    peak = _PEAK.search(summary)
    loud = float(lufs.group(1)) if lufs and lufs.group(1) != "-inf" else None
    true_peak = float(peak.group(1)) if peak and peak.group(1) != "-inf" else None
    report.metrics["integrated_lufs"] = loud
    report.metrics["true_peak_dbfs"] = true_peak
    if true_peak is not None:
        report.add("clipping", "warn" if true_peak > -0.3 else "pass",
                   f"true peak {true_peak:.1f} dBFS")
    sounding = any(c.use_source_audio for c in plan.track_clips(Track.V1)) or \
        bool(plan.track_clips(Track.M1))
    if loud is None:
        report.add("loudness", "warn" if sounding else "pass",
                   "silent output" + ("" if sounding else " (no audio sources in plan)"))
    else:
        level: Status = "warn" if loud < -35 or loud > -5 else "pass"
        report.add("loudness", level, f"{loud:.1f} LUFS integrated")

    starts = [float(m.group(1)) for m in _SILENCE_START.finditer(log)]
    ends = [float(m.group(1)) for m in _SILENCE_END.finditer(log)]
    silences = [(max(0.0, s), ends[i] if i < len(ends) else duration)
                for i, s in enumerate(starts)]
    report.silences = silences
    if sounding and silences:
        total = sum(b - a for a, b in silences)
        report.add("silence", "warn",
                   f"{len(silences)} silent stretch(es) ≥2 s, {total:.1f}s total")
    else:
        report.add("silence", "pass", "no unexpected silence" if sounding
                   else "no audio sources in plan")

    blacks = [(float(a), float(b)) for a, b in _BLACK.findall(log)]
    report.black_segments = blacks
    intended = _intended_black(plan)
    unexpected = [(a, b) for a, b in blacks
                  if not any(za <= a and b <= zb for za, zb in intended)]
    report.add("black frames", "warn" if unexpected else "pass",
               f"{len(unexpected)} unexpected black segment(s)" if unexpected
               else "none unexpected")
    return report


def write_qa(report: QAReport, output: Path) -> tuple[Path, Path]:
    json_path = output.with_suffix(".qa.json")
    md_path = output.with_suffix(".qa.md")
    json_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(report.markdown(), encoding="utf-8")
    return json_path, md_path
