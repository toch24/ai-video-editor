#!/usr/bin/env python3
"""Download real sample media for opt-in validation (``pytest -m realmedia``).

Everything lands under ``data/samples`` (git-ignored); nothing here is ever committed.
Sources are pinned to a commit or release and every file has a pinned SHA-256, so a
second run only verifies what is on disk (idempotent, no network if all files are good).
A manifest with source URL, licence, attribution and hash is written next to the files:
``data/samples/manifest.json``.

Licence groups:
- ``permissive``: Creative Commons BY, BSD or Apache material.
- ``testing``: material redistributed for testing only (PySceneDetect's resources branch,
  fair use; a CC BY-NC track). Fine for local validation, never for redistribution or
  for anything shipped. Skip it with ``--permissive-only``.

Usage::

    python scripts/fetch_sample_media.py               # fetch / verify everything
    python scripts/fetch_sample_media.py --permissive-only
    python scripts/fetch_sample_media.py --list         # show the catalogue, no network
    python scripts/fetch_sample_media.py --verify-only  # hash check, no network

Only the standard library is used. HTTPS goes through the environment's proxy settings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DEST = ROOT / "data" / "samples"

LIBROSA_DATA = "https://raw.githubusercontent.com/librosa/data/38f4b06556fa0ff1acda5e677d8ba05d1bc0fff0/audio"
OPENCV = "https://raw.githubusercontent.com/opencv/opencv/9b6287ec500ef7b327ac74c4f6c9cd84a2cbc9cd"
PSD_RES = (
    "https://raw.githubusercontent.com/Breakthrough/PySceneDetect/"
    "63e8cbb42ef1cc64fff28b0ea8d58fea94ee59fa/tests/resources"
)
LIBRISPEECH_TRANS = (
    "https://raw.githubusercontent.com/akreal/diphones/"
    "216e3462164b8496186446c56d1d35668ff1ce19/data/corpora/librispeech"
)
SKVIDEO_WHEEL = (
    "https://files.pythonhosted.org/packages/b1/a6/"
    "c69cad508139a342810ae46e946ebb3256aa6e42f690d901bb68f50582e3/"
    "scikit_video-1.1.11-py2.py3-none-any.whl"
)
SKVIDEO_WHEEL_SHA256 = "4fc131e509aaeeb0eecb6acb58b92a7ef905be5dbe27ed1d1ae089634b601f23"

PSD_LICENCE = (
    "PySceneDetect Resources License: copyrighted works provided for testing purposes only "
    "(fair use); see https://github.com/Breakthrough/PySceneDetect/blob/resources/LICENSE"
)
CC_BY_4 = "CC-BY-4.0"


@dataclass(frozen=True)
class Sample:
    name: str  # local file name under the destination folder
    url: str
    sha256: str
    licence: str
    attribution: str
    group: str  # "permissive" | "testing"
    kind: str  # video | audio | speech | text | ground-truth
    notes: str = ""
    member: str | None = None  # path inside a wheel/zip at ``url``
    archive_sha256: str | None = None


_GOLDEN_SHA256 = {
    "counter": "1bc52a0928fe1a58b972d9488e6ca02180b1f0b780a43d2d26696a02d1409604",
    "fades": "1bc52a0928fe1a58b972d9488e6ca02180b1f0b780a43d2d26696a02d1409604",
    "goldeneye-vfr": "9859c0146b5b0cbff74d25de9c48961daa5bce3dca10fe33bab3acf942b90a0f",
    "goldeneye": "dc5ac1a9d678c5f3c30b06b8f58cdaecabddf597027803ee2938939712d72103",
    "testvideo": "06c241fbad8d46955f857c1fa0058ce92e007234c279d2bfb08fe1745c6ca601",
}

SAMPLES: list[Sample] = [
    # ---------------------------------------------------------------- real footage
    Sample(
        "bigbuckbunny.mp4", SKVIDEO_WHEEL,
        "f25b31f155970c46300934bda4a76cd2f581acab45c49762832ffdfddbcf9fdd",
        "CC-BY-3.0 (Big Buck Bunny, Blender Foundation, www.bigbuckbunny.org)",
        "(c) copyright 2008, Blender Foundation", "permissive", "video",
        "Short excerpt shipped in scikit-video 1.1.11 (skvideo/datasets/data).",
        member="skvideo/datasets/data/bigbuckbunny.mp4", archive_sha256=SKVIDEO_WHEEL_SHA256,
    ),
    Sample(
        "bikes.mp4", SKVIDEO_WHEEL,
        "91028f9d6c72cc8137d8bd05678bdfcf5ab7c8fd9d7b77de70ce7a3ade257bb5",
        "BSD-3-Clause (as distributed in scikit-video 1.1.11; footage origin not stated)",
        "scikit-video authors", "permissive", "video",
        "Described upstream as 'test video data for video scene detection algorithms'.",
        member="skvideo/datasets/data/bikes.mp4", archive_sha256=SKVIDEO_WHEEL_SHA256,
    ),
    Sample(
        "vtest.avi", f"{OPENCV}/samples/data/vtest.avi",
        "45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf",
        "Apache-2.0 (as part of the OpenCV repository; footage origin not stated)",
        "OpenCV contributors", "permissive", "video",
        "Static-camera pedestrian footage, AVI container, no audio.",
    ),
    # ---------------------------------------------------------------- music and speech
    Sample(
        "vibe_ace.hq.ogg", f"{LIBROSA_DATA}/Kevin_MacLeod_-_Vibe_Ace.hq.ogg",
        "73d6443ef90a7c022f164e5aa90e56c2291585930b39b1656d0765abbc1f1779",
        CC_BY_4, "Kevin MacLeod - Vibe Ace (incompetech.com)", "permissive", "audio",
        "Jazz/electronic track with a steady beat (librosa example 'vibeace').",
    ),
    Sample(
        "nutcracker.ogg",
        f"{LIBROSA_DATA}/Kevin_MacLeod_-_P_I_Tchaikovsky_Dance_of_the_Sugar_Plum_Fairy.ogg",
        "b5c1a3e26310e6618d3c124f458654cd235650fcb9db7d711302644566600484",
        CC_BY_4, "P.I. Tchaikovsky, arr. Kevin MacLeod (incompetech.com)", "permissive",
        "audio", "Orchestral, soft onsets (librosa example 'nutcracker').",
    ),
    Sample(
        "libri1.ogg", f"{LIBROSA_DATA}/5703-47212-0000.ogg",
        "a284612b46af0535f7e1873758c4387bb8369f6dbbe192ffdec1f171108f98dd",
        CC_BY_4, "LibriSpeech SLR12 (openslr.org/12), read by Garth Comira", "permissive",
        "speech", "Read speech, The Ashiel Mystery (librosa example 'libri1').",
    ),
    Sample(
        "librispeech-5703-47212.trans.txt", f"{LIBRISPEECH_TRANS}/5703-47212.trans.txt",
        "d7882e0b5a49b85e9b69b1e80bfb05d87f91fe574b88373b863c1b6ca659d877",
        CC_BY_4, "LibriSpeech SLR12 transcripts", "permissive", "text",
        "Reference transcript for libri1.ogg (utterance 5703-47212-0000 onwards).",
    ),
    Sample(
        "choice.ogg", f"{LIBROSA_DATA}/admiralbob77_-_Choice_-_Drum-bass.ogg",
        "ac644f9645e7c15174e4a4f8561e4d1448d7f6e59ff6b0556b310ebbced879bc",
        "CC-BY-NC-3.0", "Admiral Bob - Choice (drum+bass stems, edit by Brian McFee)",
        "testing", "audio", "Drum and bass only: clear percussive beats. Non-commercial.",
    ),
    # ---------------------------------------------------------------- PySceneDetect resources
    Sample(
        "goldeneye.mp4", f"{PSD_RES}/goldeneye.mp4",
        "7262e7b13e8a3bfd389b9188b6c62583b9ba2a2fd35207862faed19d4f0ae5a1",
        PSD_LICENCE,
        "GoldenEye (1995) trailer excerpt, MGM/United Artists", "testing", "video",
        "Trailer with many hard cuts; ground truth in goldeneye.cuts.json.",
    ),
    Sample(
        "goldeneye-vfr.mp4", f"{PSD_RES}/goldeneye-vfr.mp4",
        "b9781570862a163c3da08be725f555825f1a7e7601a8c93464bee560fcd3bcce",
        PSD_LICENCE,
        "GoldenEye (1995) trailer excerpt, MGM/United Artists", "testing", "video",
        "Variable-frame-rate version of goldeneye.mp4.",
    ),
    Sample(
        "issue-134-rotate.mp4", f"{PSD_RES}/issue-134-rotate.mp4",
        "585b0d245807bb9f27509a368ba258dde3e9e2225840b828f8c958fc8bf42e88",
        PSD_LICENCE,
        "PySceneDetect test resources", "testing", "video",
        "Phone-style file with a rotation flag (PySceneDetect issue 134).",
    ),
    Sample(
        "issue-195-aspect-ratio.mp4", f"{PSD_RES}/issue-195-aspect-ratio.mp4",
        "09dfec508110b080b708bc9b45a5e7b4192f67b71dd004322dd1a2dd74cf12d1",
        PSD_LICENCE,
        "PySceneDetect test resources", "testing", "video",
        "Anamorphic file with a non-square sample aspect ratio (issue 195).",
    ),
    Sample(
        "testvideo.mp4", f"{PSD_RES}/testvideo.mp4",
        "26775661b477bd739b3ba870aed04737179518abaf2a6e516ace6c94957aaa47",
        PSD_LICENCE,
        "PySceneDetect test resources", "testing", "video",
        "Short clip with three hard cuts; ground truth in testvideo.cuts.json.",
    ),
    Sample(
        "delayed_start.mp4", f"{PSD_RES}/delayed_start.mp4",
        "0a7c0fcc74d87c53bfd34119a73516be2cfe6b1496d0aef2a5af508331af8e1f",
        PSD_LICENCE,
        "PySceneDetect test resources", "testing", "video",
        "Video stream whose first frame is not at t=0.",
    ),
    Sample(
        "counter.mp4", f"{PSD_RES}/counter.mp4",
        "6974d5052805bbcdcfd38cb09f00f6f582ce9bca41954aa036ba7ffa687e76ac",
        PSD_LICENCE,
        "PySceneDetect test resources", "testing", "video",
        "30 frames at 10 fps (3.0 s), every frame numbered: frame-accuracy checks.",
    ),
    Sample(
        "fades.mp4", f"{PSD_RES}/fades.mp4",
        "f606991c994f4d410c870de98566fa1a0feaf43c538b74eb71310c59c42179c8",
        PSD_LICENCE,
        "PySceneDetect test resources", "testing", "video",
        "Fades to/from black only, no hard cuts.",
    ),
    *(
        Sample(
            f"{stem}.cuts.json", f"{PSD_RES}/goldens/{stem}.mp4.ContentDetector.default.json",
            sha, PSD_LICENCE, "PySceneDetect golden outputs", "testing", "ground-truth",
            f"Cut frame numbers PySceneDetect's ContentDetector (default) finds in {stem}.mp4.",
        )
        for stem, sha in _GOLDEN_SHA256.items()
    ),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _download(url: str, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "ai-video-editor-samples/1"})
    fd, tmp_name = tempfile.mkstemp(dir=out.parent, prefix=".part-")
    try:
        with os.fdopen(fd, "wb") as fh, urllib.request.urlopen(request, timeout=120) as resp:
            for block in iter(lambda: resp.read(1 << 20), b""):
                fh.write(block)
        os.replace(tmp_name, out)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise


class HashMismatch(RuntimeError):
    pass


def _expected(sample: Sample, manifest: dict[str, dict[str, object]]) -> str | None:
    """Pinned hash, or (for an unpinned entry) the hash recorded on the first fetch."""
    if sample.sha256:
        return sample.sha256
    recorded = manifest.get(sample.name, {}).get("sha256")
    return str(recorded) if recorded else None


def fetch(sample: Sample, dest: Path, manifest: dict[str, dict[str, object]],
          *, verify_only: bool) -> str:
    """Make sure ``dest/sample.name`` exists with the right hash. Returns a status word."""
    target = dest / sample.name
    expected = _expected(sample, manifest)
    if target.exists():
        actual = sha256_file(target)
        if expected is None or actual == expected:
            return "ok"
        if verify_only:
            raise HashMismatch(f"{sample.name}: sha256 {actual} != expected {expected}")
        target.unlink()  # corrupt or stale: fetch again
    if verify_only:
        return "missing"
    if sample.member:
        archive = dest / ".cache" / Path(sample.url).name
        if not archive.exists() or (
            sample.archive_sha256 and sha256_file(archive) != sample.archive_sha256
        ):
            _download(sample.url, archive)
        if sample.archive_sha256 and sha256_file(archive) != sample.archive_sha256:
            archive.unlink()
            raise HashMismatch(f"{archive.name}: archive hash does not match PyPI's digest")
        with zipfile.ZipFile(archive) as zf:
            data = zf.read(sample.member)  # one member by exact name: no path traversal
        target.write_bytes(data)
    else:
        _download(sample.url, target)
    actual = sha256_file(target)
    if expected is not None and actual != expected:
        target.unlink()
        raise HashMismatch(f"{sample.name}: downloaded sha256 {actual} != expected {expected}")
    return "fetched"


def load_manifest(dest: Path) -> dict[str, dict[str, object]]:
    path = dest / "manifest.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    return {entry["name"]: entry for entry in data.get("files", []) if "name" in entry}


def write_manifest(dest: Path, entries: dict[str, dict[str, object]]) -> Path:
    path = dest / "manifest.json"
    payload = {
        "generated_by": "scripts/fetch_sample_media.py",
        "note": "Local validation media. Never commit these files. 'testing' group items "
                "are for local testing only.",
        "files": sorted(entries.values(), key=lambda e: str(e["name"])),
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    parser.add_argument("--permissive-only", action="store_true",
                        help="skip testing-only (fair use / non-commercial) material")
    parser.add_argument("--verify-only", action="store_true", help="hash check, no network")
    parser.add_argument("--list", action="store_true", help="print the catalogue and exit")
    args = parser.parse_args(argv)

    chosen = [s for s in SAMPLES if not (args.permissive_only and s.group != "permissive")]
    if args.list:
        for s in chosen:
            print(f"{s.name:36s} {s.group:10s} {s.kind:12s} {s.licence}")
        return 0
    dest: Path = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest(dest)
    failures = 0
    for sample in chosen:
        try:
            status = fetch(sample, dest, manifest, verify_only=args.verify_only)
        except (HashMismatch, OSError, KeyError, zipfile.BadZipFile) as exc:
            print(f"FAIL  {sample.name}: {exc}", file=sys.stderr)
            failures += 1
            continue
        print(f"{status:7s} {sample.name}")
        target = dest / sample.name
        if not target.exists():
            continue
        entry = {k: v for k, v in asdict(sample).items() if v not in (None, "")}
        previous = manifest.get(sample.name, {})
        entry["sha256"] = sha256_file(target)
        entry["pinned"] = bool(sample.sha256)
        entry["size_bytes"] = target.stat().st_size
        entry["fetched_at"] = (
            previous.get("fetched_at") if status == "ok" and previous.get("fetched_at")
            else datetime.now(UTC).isoformat(timespec="seconds")
        )
        manifest[sample.name] = entry
    path = write_manifest(dest, manifest)
    print(f"manifest: {path}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
