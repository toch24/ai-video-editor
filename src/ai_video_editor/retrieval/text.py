"""Small BM25 index for transcript/description/file-name search. No external services."""

from __future__ import annotations

import math
import re
from collections import Counter

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from", "has", "have", "i",
    "in", "is", "it", "its", "of", "on", "or", "so", "that", "the", "this", "to", "was", "we",
    "were", "with", "you", "your", "our", "they", "them", "then", "there", "here", "just",
    "like", "um", "uh",
})


def tokenize(text: str) -> list[str]:
    tokens = []
    for tok in _TOKEN.findall(text.lower()):
        if tok in STOPWORDS or len(tok) < 2:
            continue
        # Cheap plural/verb folding so "beaches"/"beach", "walking"/"walk" meet.
        for suffix in ("ing", "es", "s"):
            if len(tok) > len(suffix) + 3 and tok.endswith(suffix):
                tok = tok[: -len(suffix)]
                break
        tokens.append(tok)
    return tokens


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(d)) for d in documents]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        df: Counter[str] = Counter()
        for doc in self.docs:
            df.update(doc.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> list[float]:
        terms = tokenize(query)
        out = []
        for doc, length in zip(self.docs, self.lengths, strict=True):
            score = 0.0
            for t in terms:
                tf = doc.get(t, 0)
                if not tf:
                    continue
                norm = self.k1 * (1 - self.b + self.b * length / (self.avg_len or 1.0))
                score += self.idf.get(t, 0.0) * tf * (self.k1 + 1) / (tf + norm)
            out.append(score)
        return out

    def normalized_scores(self, query: str) -> list[float]:
        raw = self.scores(query)
        top = max(raw, default=0.0)
        return [s / top if top > 0 else 0.0 for s in raw]
