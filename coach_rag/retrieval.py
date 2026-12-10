"""Retrieval: BM25, dense vectors and their hybrid fusion, with metadata filters."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from coach_rag.bm25 import BM25Index
from coach_rag.documents import Document
from coach_rag.embeddings import Embedder, Matrix
from coach_rag.query import QueryFilters
from coach_rag.vector_store import VectorIndex

METHODS = ("bm25", "vector", "hybrid")


@dataclass
class Hit:
    """A retrieved document with the score that ranked it."""

    doc: Document
    score: float


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))


class Retriever:
    """Holds both indexes over the same document list."""

    def __init__(
        self, docs: list[Document], embedder: Embedder, cache_dir: str | Path | None = None
    ) -> None:
        self.docs = docs
        self.by_id = {d.id: d for d in docs}
        self.bm25 = BM25Index([d.text for d in docs])
        self.vectors = VectorIndex.build(docs, embedder, cache_dir)

    def _mask(self, filters: QueryFilters | None) -> npt.NDArray[np.bool_]:
        if filters is None or filters.is_empty():
            return np.ones(len(self.docs), dtype=bool)
        return np.array([filters.matches(d) for d in self.docs], dtype=bool)

    def _rank(
        self, scores: Matrix, mask: npt.NDArray[np.bool_], k: int, require_positive: bool = False
    ) -> list[Hit]:
        idx = np.flatnonzero(mask & (scores > 0) if require_positive else mask)
        order = idx[np.lexsort((idx, -scores[idx]))][:k]  # score desc, then stable by position
        return [Hit(self.docs[i], float(scores[i])) for i in order]

    def search(
        self,
        query: str,
        method: str = "hybrid",
        k: int = 10,
        filters: QueryFilters | None = None,
        pool: int = 50,
    ) -> list[Hit]:
        """Top-``k`` documents for ``query`` using ``bm25``, ``vector`` or ``hybrid``."""
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")
        mask = self._mask(filters)
        if method == "bm25":
            return self._rank(self.bm25.scores(query), mask, k, require_positive=True)
        if method == "vector":
            return self._rank(self.vectors.scores(query), mask, k)
        lexical = self._rank(self.bm25.scores(query), mask, pool, require_positive=True)
        dense = self._rank(self.vectors.scores(query), mask, pool)
        fused = rrf_fuse([[h.doc.id for h in lexical], [h.doc.id for h in dense]])
        return [Hit(self.by_id[i], s) for i, s in fused[:k]]
