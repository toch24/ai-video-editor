# ai-video-editor

A local-first personal AI video editor. It learns a creator's measurable editing
patterns (shot lengths, pacing, cut-to-beat alignment, transitions, B-roll cutaways,
ordering) from their previous projects and applies them to new raw footage. It is
content-type agnostic: travel montages, vlogs, tutorials, interviews and films go through
the same pipeline. No code branches on a genre; a project's free-form `--tag` only scopes
which reference projects feed a profile.

Output is an inspectable, human-editable edit plan (JSON), an FFmpeg draft with a QA
report, and exports for Premiere, Resolve, Final Cut Pro and EDL-based editors.

Status: milestones 0-8 are implemented (see [plan.md](plan.md), "Implementation status").
Whether personalization beats the generic baseline has **not** been demonstrated on real
creator data; the evaluation harness exists to measure it.

## Install

Requirements: Python 3.11+ (developed on 3.13), FFmpeg and ffprobe on `PATH`.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[scenes,audio,dev]"
cp .env.example .env        # optional; every value has a local-only default
ave doctor                  # reports required tools and optional capabilities
```

Extras: `scenes` (PySceneDetect; falls back to FFmpeg `scdet`), `audio` (librosa; falls
back to a built-in numpy beat tracker), `transcribe` (faster-whisper; `.srt`/`.vtt`
sidecar files work without it), `anthropic` (Anthropic SDK for the cloud LLM provider),
`all` (all of those), `dev` (pytest, ruff, mypy).

## Configuration

Settings come from environment variables or `.env` (see [.env.example](.env.example)):
data and output directories, FFmpeg paths, segmenter, transcriber, render quality, and the
optional LLM provider (`AVE_LLM_PROVIDER=none|anthropic|openai_compatible`,
`AVE_LLM_MODEL`, `AVE_LLM_EFFORT`, `ANTHROPIC_API_KEY`, `AVE_OPENAI_BASE_URL`,
`AVE_ALLOW_FRAME_UPLOAD`). The defaults send nothing off the machine. Global flags
`--data-dir` and `--outputs-dir` override the directories per invocation. Files the tool
writes (renders, exports, `--output` of any command) must be files inside the outputs
directory; the catalog and caches are never valid targets.

A `.env` found in the working directory is untrusted: it may set ordinary values, but
`AVE_FFMPEG`, `AVE_FFPROBE`, `AVE_LLM_PROVIDER`, `AVE_OPENAI_BASE_URL` and
`AVE_ALLOW_FRAME_UPLOAD` from it are ignored with a warning. Set those in the real
environment, point `AVE_ENV_FILE` at a file you trust, or export `AVE_TRUST_DOTENV=true`.

## Walkthrough

Run `ave --help` and `ave <group> --help` for every option. Project references are names
or ids.

### 1. Catalog reference projects and import their timelines

```bash
ave project create trip-2024 --media-root /footage/trip-2024 --tag travel
ave ingest trip-2024 /footage/trip-2024          # hashes, ffprobe, duplicate detection
ave timeline inspect /exports/trip-2024.otio     # what the file contains, without importing
ave timeline import trip-2024 /exports/trip-2024.otio
ave timeline show TIMELINE_ID                    # edit decisions and mapping confidence
```

Export from your editor once per reference project (ADR 0001):

| Editor | Export | Notes |
| --- | --- | --- |
| DaVinci Resolve 18.5+ | `.otio`, or FCP 7 XML | OTIO keeps the most |
| Premiere Pro | Final Cut Pro XML (`.xml`) | |
| Final Cut Pro | `.fcpxml` | 23.976/29.97/59.94 use a rational frame duration; other rates Final Cut has no format for are refused |
| Any | CMX 3600 `.edl`, single video track (`--rate` if the frame rate differs) | clip names, not paths; lower mapping confidence; `FCM` header (drop-frame at 29.97/59.94) |

Imports map each timeline clip to catalogued source media and report the match method,
confidence and unmapped clips; effects OTIO cannot represent are listed as warnings.

If you only have a finished video, ingest it with `--role reference_render` and run
`ave timeline add-render PROJECT ASSET_ID`. Its statistics are labelled
`rendered_output`, are limited, and are never treated as timeline facts.

### 2. Build a profile

```bash
ave profile build me --tag travel     # also: --timeline ID (exact set), --exclude ID
ave profile show me                   # values with sample counts, provenance, confidence
ave profile prefs me --avoid-transition dip_to_black --captions --min-shot 0.8
ave profile prefs me --max-pause 1.0  # longest pause kept inside speech (seconds)
ave profile list                      # evaluation profiles are hidden unless --all
```

Every `build`, `prefs` and `learn` saves a new profile version. Values with too little
data are marked low-confidence and defaults carry `default` provenance.

Speech pauses: the profile records the pauses a creator keeps inside a speech clip and
the ones they cut out with a jump cut, and infers the longest pause they keep. Speech
plans cut longer pauses between transcript segments (never inside one), keeping the
creator's lead-in and tail at each cut. The limit comes from `--max-pause`, else the
profile, else a labelled default of 0.8 s; the plan notes say which and how much was cut.

### 3. Analyze new footage

```bash
ave project create tokyo --media-root /footage/tokyo --tag travel
ave ingest tokyo /footage/tokyo
ave ingest tokyo /music --role music
ave analyze tokyo        # segments, visual samples, transcript, audio; cached and resumable
ave assets tokyo; ave shots tokyo
ave search tokyo "street food at night" --profile me
ave describe tokyo       # optional: needs an LLM provider; frames go out only if allowed
```

Stages can be selected with `--stage segments|visual|transcript|audio`. Missing optional
capabilities (for example no transcriber) are reported as unavailable, not as errors.

### 4. Plan

The baseline planner is deterministic and needs no API. `--planner auto` (default) uses
the configured LLM and falls back to the baseline; `llm` requires a provider. The LLM
chooses among bounded candidates; code owns timing and validation
([ADR 0004](docs/adr/0004-llm-providers-and-privacy.md)).

```bash
# Music-driven travel montage: cuts snap to the beat grid of the music asset
ave plan create tokyo --target 45 --aspect 9:16 --music MUSIC_ASSET_ID --profile me

# Speech-driven vlog with B-roll cutaways and captions (driver inferred from speech coverage)
ave plan create tokyo --target 240 --driver speech --captions --burn-in \
    -i "open with the ramen shop story"

# Script-ordered film scene assembly: takes matched to the script text
ave plan create scene12 --ordering script --script scene12.txt --no-music --no-captions

# Generic baseline for comparison, or no music even if the project has some
ave plan create tokyo --target 45 --no-profile
```

Other useful options: `--driver`, `--ordering`, `--include-asset`, `--exclude-asset`,
`--tolerance`, `--strict-duration`, `--seed`. Then `ave plan show|list|validate`.
Each plan stores its warnings, the profile version used, per-clip rationale and evidence,
and (for the LLM planner) provider, model and prompt hash.

### 5. Render and QA

```bash
ave render PLAN_ID --quality draft     # or final; --output PATH (inside the outputs dir)
```

The render is FFmpeg only (no model-produced commands) and writes a QA report next to it
(duration within tolerance, streams readable, source ranges valid, loudness, unexpected
silence or black, frozen picture). Values FFmpeg cannot use (output size, fps, loudness
target, gains, fades) are checked by `ave plan validate`, before any encode. Anamorphic
sources are rendered at their display shape and late-starting source audio stays in sync.

### 6. Review, correct, learn

```bash
# Inline corrections: each saves a new revision and records feedback events
ave plan edit PLAN_ID --reject c007 --trim c003::1.5 --move c004:0 \
    --transition c006:crossfade:0.5 --keep c001 --note "too long in the market"

# Or a replayable corrections file
ave feedback template PLAN_ID          # writes an example using the plan's real clip ids
ave feedback apply PLAN_ID corrections.json

ave plan diff PLAN_ID REVISION_ID      # original vs. revision
ave feedback list --plan PLAN_ID

# NLE round trip: export, edit in your NLE, re-import the changes as corrections
ave export PLAN_ID --format fcp_xml
ave feedback import-timeline PLAN_ID edited.xml

ave profile learn me                   # new version with preferences learned from feedback
```

Learning is transparent: shot-length scale and transition bias are shrunk by `n/(n+5)`
so a few corrections move preferences only a little, and rejected or replaced clips are
down-weighted (not banned) in later retrieval. One correction never rewrites history;
originals and revisions are both kept.

### 7. Export to an NLE

```bash
ave export formats
ave export PLAN_ID --format otio --output exports/draft.otio   # otio | fcp_xml | fcpx_xml | edl
```

What each format keeps (tracks, transitions, speed, re-import matching) is tabulated in
[ADR 0001](docs/adr/0001-timeline-interchange.md); losses are reported as export warnings.

### 8. Evaluate

```bash
ave eval run --holdout TIMELINE_ID --holdout OTHER_TIMELINE_ID
ave eval report RUN_ID
ave eval rubric PLAN_ID                # blind rating sheet
ave eval rate PLAN_ID --style 4 --pacing 3 --corrections 5 --rater me
ave eval ratings                       # summarized by condition
```

`eval run` plans each held-out project again, with a profile built from the other
timelines, under four conditions (`baseline`, `statistics`, `retrieval`, `corrections`),
and compares each plan with the creator's actual edit. Reports include sample sizes and
say "insufficient data" for small n. The `corrections` condition is not strictly
leave-one-out (see limitations). Metrics are a proxy for style fidelity; the creator
rubric (style, clip choice, pacing, coherence, music, transitions, corrections needed) is
the intended judge.

## How content types are handled

See [ADR 0003](docs/adr/0003-content-agnostic-editing.md) and plan.md section 2a.

- **Edit driver** (`speech`, `music`, `visual`, `mixed`): inferred from reference timelines
  (speech coverage, music presence, cut-to-beat lift over chance) and from the new
  footage; `--driver` or `profile prefs --driver` overrides.
- **Ordering** (`chronological`, `source`, `script`, `free`): inferred from the rank
  correlation of timeline order and capture time; `--ordering` / `--script` override.
- **Sections and scale**: shot-length distributions are per section (intro/body/outro) and
  candidate sets are bounded per section, so long footage is planned in sections.
- Defaults without creator data are neutral and labelled `default`.

## Privacy

Nothing leaves the machine with the defaults (`AVE_LLM_PROVIDER=none`). Analysis,
transcription (faster-whisper or sidecars), planning, rendering and export are local. Data
can leave only if you configure a cloud provider: then planning prompts (candidate ids,
file names, transcript snippets, profile statistics; no file paths) are sent, and sampled
frames are sent only if `AVE_ALLOW_FRAME_UPLOAD=true`. An OpenAI-compatible server on
`localhost` counts as local. Plans record when a prompt was sent. Details in
[ADR 0004](docs/adr/0004-llm-providers-and-privacy.md).

## Architecture (`src/ai_video_editor/`)

| Module | Role |
| --- | --- |
| `cli.py`, `cli_feedback.py`, `cli_eval.py`, `cli_export.py` | click commands |
| `config.py`, `workspace.py`, `errors.py`, `tools.py` | settings, catalog + paths facade, errors, tool checks |
| `domain/` | Pydantic models: assets, shots, timelines, `EditPlan`, `CreatorProfile` |
| `storage/` | SQLite JSON-record repository ([ADR 0002](docs/adr/0002-storage.md)) |
| `ingest/`, `media/` | inventory, hashing, ffprobe/FFmpeg wrappers |
| `analysis/` | segmentation, visual samples, transcription, audio/beats, optional descriptions |
| `timeline/` | OTIO import/relinking, export adapters |
| `style/` | statistics, profile builder, historical edit examples, report |
| `retrieval/` | candidate scoring and ranking |
| `planning/` | context, baseline and LLM planners, compiler, validation, providers |
| `rendering/` | FFmpeg renderer, captions, QA |
| `feedback/` | corrections, plan diff, preference learning |
| `evaluation/` | leave-one-out harness, metrics, rubric |

## Tests

```bash
.venv/bin/python -m pytest -q -W ignore::DeprecationWarning
.venv/bin/ruff check src tests
.venv/bin/mypy
```

Tests need no network or API keys; media tests generate tiny synthetic clips with FFmpeg
(`tests/media_factory.py`, `tests/realmedia/synth.py`) and are skipped if FFmpeg is
missing. The last full run is recorded in plan.md ("Implementation status").

Real-media tests are opt-in. Fetch the pinned, hash-checked samples (about 50 MB, into
the git-ignored `data/samples`; `--permissive-only` skips fair-use/CC-BY-NC material,
`--verify-only` re-checks hashes offline), then select the `realmedia` marker:

```bash
.venv/bin/python scripts/fetch_sample_media.py
.venv/bin/python -m pytest -m realmedia tests/realmedia
```

Results, accuracy and timings on those samples are in
[docs/real-media-testing.md](docs/real-media-testing.md).

## Known limitations

- No evidence yet on real creator data that personalization beats the baseline; the
  synthetic smoke evaluation (n=2) shows only that the pipeline runs.
- The `corrections` evaluation condition is not strictly leave-one-out: preference
  adjustments are aggregated per profile version and may include the held-out project.
- Rendering: sequential clips, hard cuts, crossfades, dips, speed, captions and music
  bed only; no effects, titles, color or multicam. OTIO speed fidelity is partial
  (dropped in FCPX export; FCP 7 XML keeps constant speed as a Premiere Time Remap,
  ramps import at their average speed and reverse plays forward; Time Remap has not
  been checked in a real Premiere or Resolve).
- Third-party CMX 3600 dissolves may map to the outgoing clip (reel/clip comments), and
  EDL relinking is name/timecode based.
- A rejected clip can still be re-chosen when the footage has too few distinct shots; the
  penalty (x0.3) cannot override a material shortage.
- A transition on the creator's avoid list added by a user correction fails validation
  rather than being treated as an override (product decision pending).
- Visual similarity uses a small built-in colour/layout embedding; there is no CLIP/SigLIP
  adapter yet, so semantic search relies on metadata, transcript text, optional LLM shot
  descriptions and historical examples.
- Cuts inside speech snap to sentence boundaries, not word boundaries. Pause tightening
  cuts only between transcript segments and only in the baseline planner (not the LLM
  planner).
- Real-media testing covered a small sample set (11 videos, 3 music tracks, 1 speech
  recording); no phone VFR, HDR, 10-bit, 4K or long-form footage yet. Plain `.ts` files
  are not ingested (`.mts`/`.m2ts` are), and only the first audio stream is used.
