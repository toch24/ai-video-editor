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
| `fcp_xml` | all four | crossfade and dip, centred on the cut | kept (Premiere `Time Remap` filter; first source frame within half a programme frame) | clip id (`ave_clip=plan/clip` clip comment) |
| `fcpx_xml` | all four | dropped | dropped | source overlap |
| `edl` | V1 only | dissolves; a dip is written as a dissolve with a `DIP TO BLACK` comment | kept (M2 line) | source overlap, names before paths |

### Clip speed in FCP 7 XML

The OTIO FCP 7 adapter neither writes nor interprets speed: it drops `LinearTimeWarp` on
export and reads a `<filter>` as an opaque effect. Premiere Pro represents a constant
speed change as a `Time Remap` filter on the clipitem (Resolve's FCP 7 XML uses the same
`timeremap` filter; only Premiere-structured samples were available to test against):

```xml
<filter><effect>
  <name>Time Remap</name><effectid>timeremap</effectid>
  <effectcategory>motion</effectcategory><effecttype>motion</effecttype>
  <mediatype>video</mediatype>
  <parameter authoringApp="PremierePro"><parameterid>variablespeed</parameterid>...<value>0</value></parameter>
  <parameter authoringApp="PremierePro"><parameterid>speed</parameterid>...<value>200</value></parameter>
  <parameter authoringApp="PremierePro"><parameterid>reverse</parameterid>...<value>FALSE</value></parameter>
  <parameter authoringApp="PremierePro"><parameterid>frameblending</parameterid>...<value>FALSE</value></parameter>
</effect></filter>
```

and gives that clipitem's `in`/`out` in **retimed** frames: one per timeline frame, so
`out - in` equals `end - start` and the first media frame is `in * speed` (checked against
the Premiere sample in otio-fcp-adapter's `empty_name_tags.xml`: a 155-frame file at
108.451% spans `in` 0 to `out` 143 over 143 timeline frames).

- Export (`timeline/export.py`, `_write_fcp7`): sped clips are laid out with retimed source
  starts, written by the adapter, and a `Time Remap` filter is added to every clipitem
  (V1, V2 and the A1 sound twin, with `mediatype` audio) whose `ave_clip` comment names a
  sped plan clip. `in` is a whole retimed frame, so a sped clip's first source frame lands
  within half a programme frame (`speed / 2` source frames) of the plan's.
- Import (`timeline/adapters.py`): a `timeremap` effect sets `RawClip.speed` to
  `speed / 100` and converts the retimed source start back to media time
  (`available_start + (in - available_start) * speed`), so the documented convention
  (source start in media time, source duration = timeline duration × speed) holds for
  every format. A speed ramp (`variablespeed` 1) is imported at the filter's average
  speed and reverse playback (`reverse` TRUE or a negative speed) as forward; both are
  recorded as unsupported effects, warned about, and make the import `partial`.
- Rewriting an imported FCP 7 file with OTIO's own writer drops the filter while keeping
  the retimed `in`/`out`, so edits meant for re-import should come from the NLE, not from
  an OTIO round trip of the XML.

Re-importing an edited export (`ave feedback import-timeline`) turns the user's NLE changes
into a revision plus feedback events; a format's own losses (for example a dip written as an
EDL dissolve) are not recorded as user corrections.
