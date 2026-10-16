# ADR 0001: Timeline interchange through OpenTimelineIO

Status: accepted (Milestone 0); fidelity validated against generated fixtures in Milestone 3.

## Context

Reference edits are the most valuable training signal: they show exactly which source
ranges a creator chose, in what order, for how long, and with which transitions. Parsing
proprietary project files (`.prproj`, `.drp`, `.fcpbundle`) directly is brittle and
version-dependent.

## Decision

Import reference timelines through OpenTimelineIO (OTIO) 0.17+ and its maintained
adapter plugins, using formats every mainstream editor can export:

| Editor | Export to use | Adapter |
| --- | --- | --- |
| DaVinci Resolve 18.5+ | `.otio` (native) or FCP 7 XML | `otio_json`, `fcp_xml` |
| Premiere Pro | Final Cut Pro XML (`.xml`) | `fcp_xml` (otio-fcp-adapter) |
| Final Cut Pro | `.fcpxml` | `fcpx_xml` (otio-fcpx-xml-adapter) |
| Any | CMX 3600 EDL (`.edl`, single video track) | `cmx_3600` (otio-cmx3600-adapter) |

The importer flattens OTIO tracks into our own `EditDecision` records, which keep source
time and timeline time separate. We keep a small internal plan schema (`EditPlan`)
independent from OTIO and export it back to OTIO-supported formats for NLE handoff.

## Consequences

- No proprietary project parsing. Users export an interchange file once per project.
- EDL carries little: one video track, reel/clip names rather than paths, timecode-based
  source times. Relinking falls back to file names and start timecodes, and mapping
  confidence is lowered accordingly. Exported EDLs carry an `FCM` header (drop-frame at
  29.97/59.94); a drop-frame EDL read at 30 or 60 is read at the 1000/1001 rate.
- `fcpx_xml` writes 23.976/29.97/59.94 with a rational `frameDuration` (1001/N000s) and
  refuses rates Final Cut has no format for; use `otio` or `fcp_xml` for those.
- Effects, titles and generators that OTIO cannot represent are reported as warnings with
  their names, never silently dropped.
- If no timeline can be exported, a rendered reference video can still be analysed, but
  its statistics are labelled `rendered_output` and never treated as timeline facts.

## Export (Milestone 8)

Plans are exported back through the same formats (`ave export PLAN_ID --format ...`;
`ave export formats` prints a summary). Each loss is asserted in
`tests/integration/test_export.py` and reported as a warning at export time.

| Format | Tracks kept | Transitions | Clip speed | Re-import matching |
| --- | --- | --- | --- | --- |
| `otio` | V1, V2, A1 (V1 sound), A2 (music) | crossfade and dip, centred on the cut | kept | clip id (OTIO metadata) |
| `fcp_xml` | all four | crossfade and dip, centred on the cut | dropped | clip id (`ave_clip=plan/clip` clip comment) |
| `fcpx_xml` | all four | dropped | dropped | source overlap |
| `edl` | V1 only | dissolves; a dip is written as a dissolve with a `DIP TO BLACK` comment | kept (M2 line) | source overlap, names before paths |

Re-importing an edited export (`ave feedback import-timeline`) turns the user's NLE changes
into a revision plus feedback events; a format's own losses (for example a dip written as an
EDL dissolve) are not recorded as user corrections.
