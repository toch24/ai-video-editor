# Real-media testing

The default test suite runs on tiny synthetic clips from FFmpeg's `lavfi` sources. This
document covers a run of the full pipeline on **real** footage and music in October 2026:
how to fetch the samples, how the results were checked, what was measured, which bugs
it found and how they were fixed.

## Quick start

```bash
python scripts/fetch_sample_media.py            # ~50 MB into data/samples (git-ignored)
python scripts/fetch_sample_media.py --list     # catalogue and licences, no network
python scripts/fetch_sample_media.py --permissive-only   # skip testing-only material
.venv/bin/python -m pytest -m realmedia -q -W ignore::DeprecationWarning
```

The fetch script uses only the standard library. Every source is pinned to a commit or a
release file, and every file has a pinned SHA-256. A second run checks the hashes and does
not touch the network when all files are good (`--verify-only` never does). The script
writes `data/samples/manifest.json` with the source URL, licence, attribution, size, hash
and fetch time of each file. Nothing under `data/` is ever committed.

`realmedia` tests are opt-in: they are skipped unless the run selects them
(`-m realmedia`, or `AVE_REALMEDIA=1`) **and** the samples are present. They never use
the network. Regression tests for the bugs below, in `tests/realmedia/test_media_quirks.py`,
are **not** opt-in. They rebuild each real-world property with a small synthetic file
(`tests/realmedia/synth.py`), so they run in the default suite.

## Samples

| File | Source | Licence | Group | What it exercises |
| --- | --- | --- | --- | --- |
| bigbuckbunny.mp4 | scikit-video 1.1.11 wheel (PyPI) | CC-BY-3.0, Blender Foundation | permissive | 1280x720 H.264, **5.1 AAC** |
| bikes.mp4 | scikit-video 1.1.11 wheel | BSD-3-Clause as distributed (origin not stated) | permissive | 5 hard cuts, no audio, 2.35:1 |
| vtest.avi | opencv/opencv `samples/data` | Apache-2.0 as distributed (origin not stated) | permissive | **AVI / MS-MPEG4v3**, 10 fps, static camera, no audio |
| vibe_ace.hq.ogg | librosa/data | CC-BY-4.0, Kevin MacLeod | permissive | jazz/electronic, steady beat, stereo 44.1 kHz, **Ogg cover art** |
| nutcracker.ogg | librosa/data | CC-BY-4.0, Tchaikovsky arr. Kevin MacLeod | permissive | orchestral, soft onsets, mono 22.05 kHz |
| libri1.ogg + `librispeech-5703-47212.trans.txt` | librosa/data, akreal/diphones | CC-BY-4.0, LibriSpeech | permissive | real read speech + reference transcript |
| choice.ogg | librosa/data | **CC-BY-NC-3.0**, Admiral Bob | testing | drum and bass stems: clear beats |
| goldeneye.mp4, goldeneye-vfr.mp4 | Breakthrough/PySceneDetect `resources` branch | **testing only, fair use** (MGM trailer) | testing | trailer with 22 hard cuts; **variable frame rate**, audio shorter than video |
| testvideo.mp4, fades.mp4, counter.mp4, delayed_start.mp4 | same | testing only | testing | NTSC 29.97 cuts; fades only; 10 fps numbered frames; **video starting at 1.075 s** |
| issue-134-rotate.mp4, issue-195-aspect-ratio.mp4 | same | testing only | testing | **-90° rotation flag**; **anamorphic 704x576, SAR 16:11** |
| `*.cuts.json` | same (`goldens/…ContentDetector.default.json`) | testing only | testing | PySceneDetect's own expected cut frames |

Not reachable from the build environment: huggingface.co, archive.org, Wikimedia and
blender.org, so no long-form or 4K material was used.

## Ground truth and how it was established

- **Cuts.** PySceneDetect's golden files list the cuts its `ContentDetector` finds. That
  is the same algorithm as our `scenedetect` segmenter, so they are **not independent**.
  Cuts were therefore checked by eye on frame contact sheets around each disputed position
  (`ffmpeg -vf select=…,tile=…`). Results: the 4 golden cuts sampled in goldeneye.mp4
  (frames 90, 210, 259, 374) are real. The trailer also has a **2-frame flash cut** at
  frame 1176 (FBI screen, frames 1174–1175) that the goldens omit because of
  PySceneDetect's 15-frame minimum scene length. All 5 bikes.mp4 cuts (frames 30, 76, 137,
  187, 242) are real. testvideo.mp4 frame 394 is a cut from black into a dim shot.
  bigbuckbunny.mp4 and vtest.avi are single shots. The verified lists are in
  `tests/realmedia/realdata.py`.
- **VFR golden frames.** The frame numbers in goldeneye-vfr's golden file are on the
  nominal 23.976 grid (`seconds = frame / (24000/1001)`), not decoded-frame indices: the
  file has 1980 decoded frames, but its goldens go up to 2873.
- **Tempo.** No sample has an independently published tempo that could be reached. The reference
  values (choice 136, vibe_ace 129.2, nutcracker 107.7 BPM) are librosa 1.0's estimates,
  cross-checked with a separate measurement: the median inter-onset interval of
  kick-band (<150 Hz) energy peaks. For choice this gives 134.2 BPM (0.447 s, close to
  librosa's 0.441 s beat). For vibe_ace the kick interval (0.499 s) is not the beat:
  the kick pattern is syncopated. For nutcracker (no kick drum) the cross-check is
  meaningless. So these are **estimates with partial corroboration**, not ground truth.
  Tracker behaviour was also measured on synthetic drum patterns whose tempo is known by
  construction.
- **Speech.** No sample video contains verifiable speech. `talk.mp4` is built at test
  time from vtest.avi's picture plus libri1.ogg (a real LibriSpeech recording, 48 kHz
  stereo AAC). Its sidecar `.srt` uses the official LibriSpeech transcript text. Cue times
  are the speech runs between pauses found by `silencedetect` (-35 dB, 0.15 s), so they
  are accurate to the phrase but **not forced-aligned**.

## Results

Environment: FFmpeg 6.1.1, PySceneDetect 0.7.2, OpenCV 5.0.0, librosa 1.0.0, Python 3.13,
on the shared CI container (timings are wall clock, single run, indicative only).

### Shot boundaries

Threshold 27 (scenedetect), 0.3 (ffmpeg scene score, the mapped default); a match is
within 1.5 frames.

| File | Reference cuts | scenedetect: hits / false / missed | ffmpeg: hits / false / missed |
| --- | --- | --- | --- |
| goldeneye.mp4 (82.6 s, 720p) | 22 verified | 21 / 0 / 1 (the 2-frame flash) — 3.3 s | 18 / 0 / 4 — 3.7 s |
| goldeneye-vfr.mp4 (120.5 s) | 21 golden | 21 / 0 / 0 — 3.5 s | 17 / 1* / 4 — 4.2 s |
| testvideo.mp4 | 3 golden | 3 / 0 / 0 | 2 / 0 / 1 (cut from black) |
| bikes.mp4 | 5 verified | 5 / 0 / 0 | 4 / 0 / 1 |
| fades.mp4, bigbuckbunny.mp4, vtest.avi | 0 | 0 false | 0 false |
| counter.mp4 | 0 golden | 2 "cuts" at 1.0 s and 2.0 s | 0 |

\* The extra ffmpeg cut on the VFR file is the same 2-frame flash: it is real.

- scenedetect hits are frame-exact (error 0 frames). VFR timing is correct: the cuts sit
  on the real presentation timestamps.
- ffmpeg's misses are dark or low-contrast transitions (3.75, 52.55, 66.32, 82.00 s in
  goldeneye; the cut from black in testvideo). It is the only detector that finds the
  flash cut.
- counter.mp4's two detections are the counter rolling over (9→10, 19→20). They are real
  content changes, and they appear because our minimum shot length is 0.4 s (4 frames at
  10 fps) instead of PySceneDetect's 15 frames.
- The analysis stage normalises segments (minimum 0.4 s, maximum 30 s), so vtest.avi
  (79.5 s, static) becomes 3 equal segments, as designed.

### Tempo and beats

| Track | librosa | numpy-dp-v1 (before) | numpy-dp-v2 (after) | beat agreement v2 vs librosa (±70 ms) |
| --- | --- | --- | --- | --- |
| choice (drum & bass) | 136.0 | **68.0** (half) | 135.8 | 98% / 96% |
| vibe_ace (jazz) | 129.2 | **64.8** (half) | 130.1 | 65% / 65% (numpy ≈25 ms earlier) |
| nutcracker (orchestral) | 107.7 | 108.0 | 108.6 | 99% / 100% |

- Median beat intervals of v2 and librosa are identical on all three tracks (0.441,
  0.464 and 0.557 s).
- Synthetic grid: 44 drum and click patterns, 70–175 BPM, with a -50 dBFS noise floor,
  tempo correct within 4%. v2 got **33/44** right with 1 half-tempo error; librosa got
  **11/44** with 17 half-tempo errors. The patterns are adversarial (kick on 1 and 3,
  optional off-beat hats), and librosa's prior prefers the slower reading there.
- Timing: on sharp synthetic attacks, v2 beats land on the attack (median offset under
  5 ms after calibration). librosa's land about 25–30 ms after it.
- Speed: v2 analyses 20 minutes of audio in 2.4 s (envelope 2.0 s, tempo under 0.1 s, DP
  0.4 s). Memory grew by 140 MB including the audio itself. The v1 envelope built the
  whole frame matrix, about 1.7 GB for 20 minutes (calculated, not measured).

### End to end (CLI, final quality, 1920x1080 at 25 fps unless noted)

| Step | Result | Time |
| --- | --- | --- |
| `ave ingest` 11 videos + 3 music + speech folder | all readable, no duplicates | 2.1 s total |
| `ave analyze` (370 s of video, 206 s of music) | 30 stages complete, 5 transcripts unavailable (no sidecar, no whisper) | 27.8 s |
| ↳ per stage, forced | segments 11.2 s (ffmpeg segmenter 14.0 s), visual 9.6 s, audio 7.7 s | |
| music montage, 30 s over vibe_ace (11 clips, 5 sources incl. VFR, rotated, AVI) | QA PASS; every V1 cut on a librosa beat; rendered cuts within 0.018 s of the plan where visible | plan 0.5 s, render 49.5 s |
| visual edit, 20 s, no music | QA PASS (after the QA fix below; was WARN) | render 32.9 s |
| visual edit, 20 s, 9:16 (1080x1920) | QA PASS (was WARN) | render 43.7 s |
| speech edit from talk.mp4 + sidecar, captions burned in | QA PASS, -19.7 LUFS, whole sentence kept | render 17.0 s |
| `ave export` fcp_xml / otio | written; the OTIO re-reads with the same clip count | 0.5 s each |

A frame-content check compared each rendered clip's middle frame with the source frame
at the mapped source time. All clips, VFR ones included, match within one or two frames
(mean absolute difference under 2/255 at the best offset).

The opt-in suite (`pytest -m realmedia`: 18 tests) takes about 60 s.

## Bugs found on real media and fixed

Each fix has a regression test in `tests/realmedia/test_media_quirks.py` that failed first.

1. **Numpy beat tracker reported half the tempo** on real drum-and-bass and jazz (68 and
   64.8 BPM). The bar-level pulse (kick on 1 and 3) correlates more strongly than the beat.
   Fix (`analysis/audio.py`, method `numpy-dp-v2`): a log-power mel spectral-flux envelope
   (mean over 64 bands), plus Ellis's TPS2/TPS3 meter check in `estimate_tempo`. The
   frame-to-time offset was calibrated (an attack shows up about 73% of the way into the
   window, not at its centre), so beats now sit on attacks instead of 33 ms early. The
   envelope is computed in blocks of frames instead of one full frame matrix.
2. **Audio that starts after the video was analysed on the wrong clock.** Raw PCM decoding
   dropped the lead-in, so silences, onsets and beats were shifted earlier by the offset
   (common in camera files). Fix (`media/ffmpeg.py`): decode with
   `aresample=async=1:min_hard_comp=0.1:first_pts=0` (ffmpeg's `-async 1`), which pads
   late starts and gaps.
3. **Audio shorter than the picture** (goldeneye-vfr: audio ends at 82.6 s of 120.45 s):
   the silent tail was not marked. Fix (`analysis/audio.py`): add a trailing silence range
   and a note.
4. **Variable frame rate took its average as the frame rate** (16.44 fps for a 23.976
   file). That rate drives output fps choice and export rates. Fix
   (`ingest/inventory.py`, `choose_frame_rate`): use the nominal rate when it is standard,
   otherwise the standard rate nearest the average; never a 90 kHz or 1 kHz timebase.
   Record `frame_rate_mode`, `avg_frame_rate` and `r_frame_rate` as probe facts.
5. **Anamorphic footage was squeezed.** SAR 16:11 PAL was treated as 704x576 instead of
   1024x576. Fix: probe facts record SAR and display size; `display_dimensions()` applies
   them (with rotation); visual sampling uses it; `extract_frame` resamples to square
   pixels.
6. **Interlaced video got no cuts at all, silently.** OpenCV 5.0's bundled decoder fails
   the interlaced conversion and hands PySceneDetect the same unwritten buffer for every
   frame (black on first use, stale memory after other OpenCV work). Fix
   (`analysis/segmentation.py`): a no-op `DecodeWatcher` detector rides along in the same
   pass. If every frame was identical while ffmpeg sees a changing picture, the segmenter
   falls back to ffmpeg and records `ffmpeg` as the method.
7. **Frame extraction in the last GOP of an MPEG-TS** (`.ts`/`.mts`/`.m2ts`) returned
   nothing: input seeking lands after the last keyframe. Fix: `extract_frame` retries with
   an output seek.
8. **QA flagged silence from footage without sound** (vtest.avi, bikes.mp4 in a no-music
   edit) as a defect. Fix (`rendering/qa.py`): silences inside expected-quiet zones are not
   warned about. Those zones are V1 clips with no usable source audio, plus the source's
   own analysed silences, minus music coverage. QA also gained a **frozen picture** check
   (`freezedetect`, at least 2 s, black excluded). It catches a source that decoded short
   and was padded by the renderer's `tpad` clone. It raised no warning on any real render.
9. **Stale catalogue records.** Assets probed before these facts existed would never get
   them, because unchanged files are not re-probed. Fix: probe facts carry
   `probe_version`; an older record is re-probed on the next `ave ingest` (analysis kept).
   The `segments` stage is re-keyed for interlaced files and the `visual` stage for
   anamorphic files; the `audio` stage is keyed on tracker version and librosa
   availability.

## Found on real media, outside the files changed here

- **Renderer: anamorphic sources are cropped and squeezed.** `_scale_chain` scales coded
  pixels; it should first resample to square pixels with
  `scale=trunc(iw*sar/2)*2:ih,setsar=1`, which is a no-op for square or unknown SAR.
  Verified on issue-195: the render cut about 31% of the picture height.
- **Renderer: a clip starting in the last GOP of an MPEG-TS file renders zero frames.**
  ffmpeg exits 0, so the empty intermediate only fails later at assembly ("End of file").
  The intermediate should be checked for frames, with a retry using output seeking
  (`-i src -ss t`).
- **Renderer: late-starting source audio plays early.** The clip's audio is aligned with
  `asetpts=PTS-STARTPTS`, which removes the lead-in exactly as the analysis decoder used
  to. Measured: a clip from 0.25 s of a file whose audio starts at 1.0 s put clicks that
  belong at 0.75/1.75/2.75 s of the program at 0.03/1.03/2.03 s. The fix is the same
  `aresample=async=1:first_pts=0`.
- **FCP 7 XML export** labels every source file with the sequence rate (25), even 23.976
  and 10 fps sources.
- **Speech planning with a strict target just under one long sentence** (14 s target,
  14.5 s sentence) fails validation. The CLI then prints only "the generated plan failed
  validation", without the reasons.
- **The planner can pick visually identical material from two files** (goldeneye.mp4 and
  its VFR re-encode) in one edit: near-duplicates are not detected across assets with
  different hashes.

## Limitations of this validation

- Small sample: 11 videos (about 6 minutes), 3 music tracks, 1 speech recording; no real
  phone VFR, HDR, 10-bit, 4K or long-form footage. Some edge cases (interlacing, MPEG-TS,
  3-channel MJPEG AVI, 8 kHz and 96 kHz audio, Opus/WebM, two audio streams) were tested
  only with synthetic files. Two audio streams: analysis uses the first, and the probe
  facts record the count.
- The cut references depend partly on PySceneDetect and partly on manual visual checks of
  sampled positions. Not every frame of every file was inspected.
- The tempo references are librosa estimates, corroborated for one track only. Beat
  agreement says the two trackers agree, not that either one is right.
- No transcription model was available (faster-whisper not installed; huggingface.co not
  reachable). Speech was tested only through sidecar subtitles.
- OpenCV's FFmpeg still prints swscaler errors to stderr for interlaced input; the results
  are handled correctly, but the noise remains.
