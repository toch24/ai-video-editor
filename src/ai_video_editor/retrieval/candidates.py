"""Selection units ("candidates") and their ranking.

A candidate is a source range the planner may use:
- ``speech`` units are sentence-aligned transcript ranges (merged across short pauses),
  so a speech-driven edit never needs to cut mid-sentence;
- ``visual`` units are shots without significant speech, used whole or trimmed to the
  best-quality window.

Every candidate is scored by transparent named components (quality, relevance to the
user's instructions, similarity to the creator's historical kept/rejected examples), and
carries a plain-language explanation plus evidence ids.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from ai_video_editor.analysis.visual import VisualSamples, load_shot_embedding
from ai_video_editor.domain.models import (
    EditExample,
    FeedbackEvent,
    MediaAsset,
    MediaRole,
    Project,
    Shot,
    Transcript,
    TranscriptSegment,
)
from ai_video_editor.domain.profile import CreatorProfile
from ai_video_editor.media.images import hamming
from ai_video_editor.retrieval.text import BM25, tokenize
from ai_video_editor.style.features import FEATURE_NAMES, FEATURE_SCALE, ProjectNorms, shot_features
from ai_video_editor.workspace import Workspace

SPEECH_MERGE_GAP = 0.6
MAX_SPEECH_UNIT = 15.0
EDGE_TRIM = 0.25
SPEECH_SHOT_RATIO = 0.5


@dataclass
class Candidate:
    id: str
    kind: str  # "speech" | "visual"
    media_asset_id: str
    filename: str
    shot_id: str | None
    source_start: float
    source_end: float
    order_key: tuple[float, str, float]
    capture_time: datetime | None = None
    text: str = ""
    description: str = ""
    features: dict[str, float] = field(default_factory=dict)
    quality: float = 0.5
    quality_notes: list[str] = field(default_factory=list)
    speech_ratio: float = 0.0
    dhash: str | None = None
    embedding: np.ndarray | None = None
    sentences: list[tuple[float, float]] = field(default_factory=list)
    # Source ranges the user rejected in earlier revisions; best_window steers around them.
    rejected_ranges: list[tuple[float, float]] = field(default_factory=list)
    components: dict[str, float] = field(default_factory=dict)
    score: float = 0.0
    evidence: list[str] = field(default_factory=list)
    explanation: str = ""

    @property
    def duration(self) -> float:
        return self.source_end - self.source_start

    def summary(self) -> dict[str, object]:
        return {
            "id": self.id, "kind": self.kind, "file": self.filename,
            "start": round(self.source_start, 2), "end": round(self.source_end, 2),
            "duration": round(self.duration, 2), "score": round(self.score, 3),
            "text": self.text[:160], "description": self.description[:160],
            "explanation": self.explanation, "evidence": self.evidence[:3],
        }


def _quality(shot: Shot | None, features: dict[str, float]) -> tuple[float, list[str]]:
    notes: list[str] = []
    z = 0.8 * float(np.clip(features.get("sharpness_z", 0.0), -3, 3))
    if z > 0.8:
        notes.append("sharp")
    elif z < -0.8:
        notes.append("soft")
    q = shot.quality if shot else None
    if q is not None:
        if q.brightness is not None and q.brightness < 0.1:
            z -= 2.0
            notes.append("very dark")
        elif q.brightness is not None and q.brightness > 0.93:
            z -= 1.5
            notes.append("overexposed")
        if q.black_ratio is not None and q.black_ratio > 0.5:
            z -= 3.0
            notes.append("mostly black")
    motion = features.get("motion_z", 0.0)
    if motion > 2.5:
        z -= 0.7 * (motion - 2.5)
        notes.append("very shaky or fast")
    return 1.0 / (1.0 + math.exp(-z)), notes


def merge_speech_segments(
    segments: list[TranscriptSegment], *, gap: float = SPEECH_MERGE_GAP,
    max_len: float = MAX_SPEECH_UNIT,
) -> list[list[TranscriptSegment]]:
    groups: list[list[TranscriptSegment]] = []
    for seg in sorted(segments, key=lambda s: s.start):
        if not seg.text.strip() or seg.end <= seg.start:
            continue
        if groups:
            cur = groups[-1]
            if seg.start - cur[-1].end <= gap and seg.end - cur[0].start <= max_len:
                cur.append(seg)
                continue
        groups.append([seg])
    return groups


class CandidatePool:
    """All candidates for a project, plus the per-asset data needed to trim them."""

    def __init__(self, ws: Workspace, project: Project, *,
                 asset_ids: list[str] | None = None, exclude_asset_ids: list[str] | None = None):
        self.ws = ws
        self.project = project
        assets = [
            a for a in ws.assets(project.id, usable_only=True)
            if a.role == MediaRole.FOOTAGE and a.has_video
            and (not asset_ids or a.id in asset_ids)
            and a.id not in (exclude_asset_ids or [])
        ]
        self.assets: dict[str, MediaAsset] = {a.id: a for a in assets}
        ids = sorted(self.assets)
        self.shots: dict[str, list[Shot]] = {}
        for shot in ws.repo.list(Shot, media_asset_id=ids):
            self.shots.setdefault(shot.media_asset_id, []).append(shot)
        for shots in self.shots.values():
            shots.sort(key=lambda s: s.source_start_seconds)
        self.transcripts: dict[str, Transcript] = {
            t.media_asset_id: t for t in ws.repo.list(Transcript, media_asset_id=ids)
        }
        self.norms = ProjectNorms.from_shots([s for v in self.shots.values() for s in v])
        self._samples: dict[str, VisualSamples | None] = {}
        self.candidates = self._build()
        self.by_id = {c.id: c for c in self.candidates}

    # ------------------------------------------------------------------ construction

    def _order_key(self, asset: MediaAsset, t: float) -> tuple[float, str, float]:
        ts = asset.creation_time.timestamp() if asset.creation_time else 0.0
        return ts, asset.filename.lower(), t

    def _shot_at(self, asset_id: str, start: float, end: float) -> Shot | None:
        best, best_overlap = None, 0.0
        for shot in self.shots.get(asset_id, []):
            overlap = min(end, shot.source_end_seconds) - max(start, shot.source_start_seconds)
            if overlap > best_overlap:
                best, best_overlap = shot, overlap
        return best

    def _build(self) -> list[Candidate]:
        out: list[Candidate] = []
        cache = self.ws.settings.cache_dir
        for asset in sorted(self.assets.values(), key=lambda a: self._order_key(a, 0.0)):
            transcript = self.transcripts.get(asset.id)
            stem = Path(asset.filename).stem.replace("_", " ").replace("-", " ")
            duration = asset.duration_seconds or 0.0
            if transcript is not None:
                for n, group in enumerate(merge_speech_segments(transcript.segments)):
                    start, end = group[0].start, min(group[-1].end, duration)
                    if end - start < 0.3:
                        continue
                    shot = self._shot_at(asset.id, start, end)
                    feats = shot_features(shot, self.norms, duration=end - start,
                                          speech_ratio=1.0)
                    q, notes = _quality(shot, feats)
                    probs = [math.exp(s.avg_logprob) for s in group if s.avg_logprob is not None]
                    if probs:
                        q = 0.7 * q + 0.3 * float(np.mean(probs))
                    out.append(Candidate(
                        id=f"sp_{asset.id.removeprefix('asset_')}_{n:04d}",
                        kind="speech", media_asset_id=asset.id, filename=asset.filename,
                        shot_id=shot.id if shot else None, source_start=start, source_end=end,
                        order_key=self._order_key(asset, start), capture_time=asset.creation_time,
                        text=" ".join(s.text.strip() for s in group),
                        description=" ".join(p for p in [stem, shot.visual_description or ""
                                                         if shot else ""] if p),
                        features=feats, quality=q, quality_notes=notes, speech_ratio=1.0,
                        dhash=shot.dhash if shot else None,
                        embedding=load_shot_embedding(cache, shot.embedding_ref) if shot else None,
                        sentences=[(s.start, min(s.end, duration)) for s in group],
                    ))
            for shot in self.shots.get(asset.id, []):
                speech = shot.speech_ratio or 0.0
                if transcript is not None and speech >= SPEECH_SHOT_RATIO:
                    continue  # covered by speech units
                start, end = shot.source_start_seconds, shot.source_end_seconds
                if end - start >= 2.0:
                    start, end = start + EDGE_TRIM, end - EDGE_TRIM
                feats = shot_features(shot, self.norms)
                q, notes = _quality(shot, feats)
                out.append(Candidate(
                    id=f"vi_{shot.id.removeprefix('shot_')}",
                    kind="visual", media_asset_id=asset.id, filename=asset.filename,
                    shot_id=shot.id, source_start=start, source_end=end,
                    order_key=self._order_key(asset, start), capture_time=asset.creation_time,
                    text=shot.transcript_text or "",
                    description=" ".join(p for p in [stem, shot.visual_description or "",
                                                     " ".join(shot.tags)] if p),
                    features=feats, quality=q, quality_notes=notes, speech_ratio=speech,
                    dhash=shot.dhash, embedding=load_shot_embedding(cache, shot.embedding_ref),
                ))
        return out

    # ------------------------------------------------------------------ trimming

    def samples(self, asset_id: str) -> VisualSamples | None:
        if asset_id not in self._samples:
            path = self.ws.settings.cache_dir / "visual" / f"{asset_id}.npz"
            self._samples[asset_id] = VisualSamples.load(path) if path.exists() else None
        return self._samples[asset_id]

    def best_window(self, cand: Candidate, length: float,
                    offset_prior: float | None = None) -> tuple[float, float]:
        """Best ``length``-second window inside a visual candidate."""
        if length >= cand.duration:
            return cand.source_start, cand.source_end
        slack = cand.duration - length
        samples = self.samples(cand.media_asset_id)
        steps = max(1, int(slack / 0.25))
        best_start, best_score = cand.source_start + slack / 2, -math.inf
        sharp = motion = None
        if samples is not None and samples.times.size:
            idx = samples.window(cand.source_start, cand.source_end)
            if idx.size >= 2:
                sharp = (samples.times[idx], np.log1p(samples.sharpness[idx]),
                         samples.motion[idx])
        for i in range(steps + 1):
            start = cand.source_start + slack * i / steps
            score = 0.0
            if sharp is not None:
                times, s, motion = sharp
                inside = (times >= start) & (times < start + length)
                if inside.any():
                    score += float(s[inside].mean()) - 4.0 * float(motion[inside].std())
            prior = 0.5 if offset_prior is None else offset_prior
            score -= 0.5 * abs((start - cand.source_start) / max(slack, 1e-6) - prior)
            if any(min(start + length, b) - max(start, a) > 0.05
                   for a, b in cand.rejected_ranges):
                score -= 100.0  # only if every window touches rejected material
            if score > best_score:
                best_start, best_score = start, score
        return best_start, best_start + length

    def sentence_trim(self, cand: Candidate, max_length: float, *,
                      length: Callable[[float, float], float] | None = None
                      ) -> tuple[float, float]:
        """Longest prefix of whole sentences that fits ``max_length`` (at least one).

        ``length(start, end)`` measures a prefix (default: its source duration), e.g. its
        length once long pauses are cut out.
        """
        if not cand.sentences:
            return cand.source_start, min(cand.source_end, cand.source_start + max_length)
        measure = length or (lambda s, e: e - s)
        end = cand.sentences[0][1]
        for _, s_end in cand.sentences:
            if measure(cand.source_start, s_end) <= max_length:
                end = s_end
        return cand.source_start, end


# ---------------------------------------------------------------------- scoring


def load_examples(ws: Workspace, profile: CreatorProfile | None) -> list[EditExample]:
    if profile is None:
        return []
    examples = ws.repo.list(EditExample, reference_timeline_id=profile.source_timeline_ids)
    feedback_ids = [e.id for e in ws.repo.list(FeedbackEvent, profile_id=profile.id)]
    for parent in _profile_lineage(ws, profile):
        feedback_ids += [e.id for e in ws.repo.list(FeedbackEvent, profile_id=parent)]
    if feedback_ids:
        examples += ws.repo.list(EditExample, feedback_event_id=feedback_ids)
    return examples


def _profile_lineage(ws: Workspace, profile: CreatorProfile) -> list[str]:
    out, current = [], profile.parent_profile_id
    while current:
        out.append(current)
        parent = ws.repo.find(CreatorProfile, current)
        current = parent.parent_profile_id if parent else None
    return out


def _feature_matrix(rows: list[dict[str, float]]) -> np.ndarray:
    m = np.full((len(rows), len(FEATURE_NAMES)), np.nan)
    scale = np.array([FEATURE_SCALE[k] for k in FEATURE_NAMES])
    for i, row in enumerate(rows):
        for j, k in enumerate(FEATURE_NAMES):
            if k in row:
                m[i, j] = row[k]
    return m * scale


def _masked_similarity(ma: np.ndarray, mb: np.ndarray) -> np.ndarray:
    """exp(-RMS distance) between scaled feature rows; NaN marks a missing feature."""
    diff = ma[:, None, :] - mb[None, :, :]
    valid = ~np.isnan(diff)
    count = valid.sum(axis=2)
    np.square(diff, out=diff)
    diff[~valid] = 0.0
    sq = diff.sum(axis=2)
    with np.errstate(invalid="ignore", divide="ignore"):
        dist = np.sqrt(sq / np.maximum(count, 1))
    return np.where(count > 0, np.exp(-dist), 0.0)


def similarity_matrix(a: list[dict[str, float]], b: list[dict[str, float]]) -> np.ndarray:
    """exp(-RMS distance over shared features); 0 where nothing is shared."""
    if not a or not b:
        return np.zeros((len(a), len(b)))
    return _masked_similarity(_feature_matrix(a), _feature_matrix(b))


# Candidate rows per block: the (rows x examples x features) temporaries stay ~10s of MB
# even with tens of thousands of (negative) examples.
_PREF_CHUNK_ELEMENTS = 1_500_000


@dataclass
class _ExampleSet:
    """Examples prepared once for blockwise similarity against candidates."""

    ids: list[str]
    features: np.ndarray  # (m, n_features), scaled, NaN = missing
    speech: np.ndarray  # (m,) bool
    emb_cols: np.ndarray  # indices of examples that have an embedding
    emb: np.ndarray | None  # (len(emb_cols), dim)

    def block(self, feats: np.ndarray, speech: np.ndarray, emb_rows: np.ndarray,
              emb: np.ndarray | None) -> np.ndarray:
        s = _masked_similarity(feats, self.features)
        # Blend in visual-embedding similarity where both sides have one.
        if emb is not None and self.emb is not None and emb_rows.size and self.emb_cols.size:
            cos = emb @ self.emb.T
            rows, cols = np.ix_(emb_rows, self.emb_cols)
            s[rows, cols] = 0.5 * s[rows, cols] + 0.5 * (cos + 1) / 2
        # Compare like with like: speech units with speech examples, pictures with pictures.
        s[speech[:, None] != self.speech[None, :]] *= 0.5
        return s


class Ranker:
    """Scores candidates with named, explainable components."""

    def __init__(self, ws: Workspace, pool: CandidatePool, *,
                 examples: list[EditExample] | None = None, k: int = 5):
        self.pool = pool
        self.k = k
        self.examples = examples or []
        self.positives = [e for e in self.examples if e.selected and e.features]
        self.negatives = [e for e in self.examples if not e.selected and e.features]
        self._example_embeddings = self._load_example_embeddings(ws)

    def _load_example_embeddings(self, ws: Workspace) -> dict[str, np.ndarray]:
        shot_ids = sorted({e.shot_id for e in self.examples if e.shot_id})
        out: dict[str, np.ndarray] = {}
        for shot in ws.repo.list(Shot, id=shot_ids):
            emb = load_shot_embedding(ws.settings.cache_dir, shot.embedding_ref)
            if emb is not None:
                out[shot.id] = emb
        return out

    def _example_set(self, examples: list[EditExample]) -> _ExampleSet:
        cols = [j for j, e in enumerate(examples)
                if self._example_embeddings.get(e.shot_id or "") is not None]
        emb = (np.stack([self._example_embeddings[examples[j].shot_id or ""] for j in cols])
               if cols else None)
        return _ExampleSet(
            ids=[e.id for e in examples],
            features=_feature_matrix([e.features for e in examples]),
            speech=np.array([e.category == "speech" for e in examples], dtype=bool),
            emb_cols=np.asarray(cols, dtype=int), emb=emb)

    def _preference(self, cands: list[Candidate]) -> tuple[np.ndarray, list[list[str]]]:
        n = len(cands)
        if not self.positives:
            return np.full(n, np.nan), [[] for _ in cands]
        pos_set = self._example_set(self.positives)
        neg_set = self._example_set(self.negatives) if self.negatives else None
        feats = _feature_matrix([c.features for c in cands])
        speech = np.array([c.kind == "speech" for c in cands], dtype=bool)
        has_emb = np.array([c.embedding is not None for c in cands], dtype=bool)
        widest = max(len(self.positives), len(self.negatives), 1) * len(FEATURE_NAMES)
        chunk = max(1, _PREF_CHUNK_ELEMENTS // widest)
        pref = np.empty(n)
        evidence: list[list[str]] = []
        # Rows are independent, so blockwise results equal the dense computation exactly;
        # only the per-row top-k survives each block.
        for lo in range(0, n, chunk):
            hi = min(n, lo + chunk)
            emb_rows = np.flatnonzero(has_emb[lo:hi])
            embs = [e for c in cands[lo:hi] if (e := c.embedding) is not None]
            emb = np.stack(embs) if embs else None
            pos = pos_set.block(feats[lo:hi], speech[lo:hi], emb_rows, emb)
            k = min(self.k, pos.shape[1])
            top_idx = np.argsort(-pos, axis=1)[:, :k]
            pos_score = np.take_along_axis(pos, top_idx, axis=1).mean(axis=1)
            evidence += [[pos_set.ids[j] for j in row[:3]] for row in top_idx]
            if neg_set is not None:
                neg = neg_set.block(feats[lo:hi], speech[lo:hi], emb_rows, emb)
                kn = min(self.k, neg.shape[1])
                neg_score = -np.sort(-neg, axis=1)[:, :kn].mean(axis=1)
                pref[lo:hi] = np.clip(0.5 + (pos_score - neg_score), 0.0, 1.0)
            else:
                pref[lo:hi] = pos_score
        return pref, evidence

    def rank(self, query: str | None = None, *, weights: dict[str, float] | None = None
             ) -> list[Candidate]:
        cands = self.pool.candidates
        if not cands:
            return []
        w = {"quality": 0.4, "relevance": 0.3, "preference": 0.3} | (weights or {})
        relevance = None
        if query and query.strip():
            index = BM25([f"{c.text} {c.description}" for c in cands])
            relevance = np.asarray(index.normalized_scores(query))
            if not relevance.any():
                relevance = None
        pref, evidence = self._preference(cands)
        for i, c in enumerate(cands):
            comps = {"quality": c.quality}
            if relevance is not None:
                comps["relevance"] = float(relevance[i])
            if not np.isnan(pref[i]):
                comps["preference"] = float(pref[i])
            active = {k: w[k] for k in comps if w.get(k, 0) > 0}
            total_w = sum(active.values()) or 1.0
            c.components = comps
            c.score = sum(comps[k] * active[k] for k in active) / total_w
            c.evidence = evidence[i]
            c.explanation = explain(c)
        return sorted(cands, key=lambda c: (-c.score, c.order_key))


def explain(c: Candidate) -> str:
    parts = [f"quality {c.components.get('quality', c.quality):.2f}"
             + (f" ({', '.join(c.quality_notes)})" if c.quality_notes else "")]
    if "relevance" in c.components:
        parts.append(f"matches the brief {c.components['relevance']:.2f}")
    if "preference" in c.components:
        parts.append(f"similar to footage this creator kept {c.components['preference']:.2f}")
    return "; ".join(parts)


def diverse_top(ranked: list[Candidate], limit: int, *, max_per_asset: int | None = None
                ) -> list[Candidate]:
    """Greedy top-``limit`` that skips near-duplicates of already chosen candidates."""
    chosen: list[Candidate] = []
    per_asset: dict[str, int] = {}
    for c in ranked:
        if len(chosen) >= limit:
            break
        if max_per_asset and per_asset.get(c.media_asset_id, 0) >= max_per_asset:
            continue
        if any(near_duplicate(c, o) for o in chosen):
            continue
        chosen.append(c)
        per_asset[c.media_asset_id] = per_asset.get(c.media_asset_id, 0) + 1
    return chosen



def _jaccard(a: str, b: str) -> float:
    ta, tb = set(tokenize(a)), set(tokenize(b))
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def near_duplicate(a: Candidate, b: Candidate) -> bool:
    """Same moment, an alternate take of the same line, or a visually identical shot."""
    if a.media_asset_id == b.media_asset_id:
        overlap = min(a.source_end, b.source_end) - max(a.source_start, b.source_start)
        return overlap > 0.5 * min(a.duration, b.duration)
    if a.kind == "speech" and b.kind == "speech":
        return _jaccard(a.text, b.text) >= 0.7
    if a.dhash and b.dhash and hamming(a.dhash, b.dhash) <= 6:
        return True
    if a.embedding is not None and b.embedding is not None:
        return float(np.dot(a.embedding, b.embedding)) > 0.985
    return False
