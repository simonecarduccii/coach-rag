"""Okapi BM25 over pre-tokenised documents (no external dependency)."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from coach_rag.embeddings import Matrix
from coach_rag.text import tokenize


class BM25Index:
    """Classic BM25 with the usual k1/b parameters."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.tfs = [Counter(tokenize(t)) for t in texts]
        self.lengths = np.array([sum(tf.values()) for tf in self.tfs], dtype=float)
        self.avgdl = float(self.lengths.mean()) if len(texts) else 0.0
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(texts)
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def scores(self, query: str) -> Matrix:
        """Return a BM25 score for every document."""
        out = np.zeros(len(self.tfs), dtype=np.float64)
        terms = [t for t in tokenize(query) if t in self.idf]
        if not terms:
            return out
        norm = self.k1 * (1 - self.b + self.b * self.lengths / (self.avgdl or 1.0))
        for term in terms:
            tf = np.array([d.get(term, 0) for d in self.tfs], dtype=float)
            out += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
        return out
