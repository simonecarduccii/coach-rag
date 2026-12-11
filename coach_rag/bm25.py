"""Okapi BM25 over pre-tokenised documents (no external dependency).

Uses an inverted index (term -> doc positions, term frequencies), so scoring a query
touches only the postings of its terms: fast enough for tens of thousands of abstracts.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np
import numpy.typing as npt

from coach_rag.embeddings import Matrix
from coach_rag.text import tokenize


class BM25Index:
    """Classic BM25 with the usual k1/b parameters."""

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        tfs = [Counter(tokenize(t)) for t in texts]
        self.n_docs = len(texts)
        self.lengths = np.array([sum(tf.values()) for tf in tfs], dtype=float)
        self.avgdl = float(self.lengths.mean()) if len(texts) else 0.0
        docs: dict[str, list[int]] = {}
        freqs: dict[str, list[float]] = {}
        for i, tf in enumerate(tfs):
            for term, f in tf.items():
                docs.setdefault(term, []).append(i)
                freqs.setdefault(term, []).append(float(f))
        self.postings: dict[str, tuple[npt.NDArray[np.int64], Matrix]] = {
            t: (np.array(docs[t], dtype=np.int64), np.array(freqs[t], dtype=np.float64))
            for t in docs
        }
        n = len(texts)
        self.idf = {
            term: math.log(1 + (n - len(ids) + 0.5) / (len(ids) + 0.5))
            for term, (ids, _) in self.postings.items()
        }
        self._norm = self.k1 * (1 - self.b + self.b * self.lengths / (self.avgdl or 1.0))

    def scores(self, query: str) -> Matrix:
        """Return a BM25 score for every document."""
        out = np.zeros(self.n_docs, dtype=np.float64)
        for term in tokenize(query):
            posting = self.postings.get(term)
            if posting is None:
                continue
            ids, tf = posting
            out[ids] += self.idf[term] * tf * (self.k1 + 1) / (tf + self._norm[ids])
        return out
