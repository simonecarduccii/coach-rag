"""Hybrid search over abstracts: BM25 + dense vectors, fused with RRF, with filters."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from coach_rag.bm25 import BM25Index
from coach_rag.embeddings import Embedder, Matrix
from coach_rag.evidence.corpus import STUDY_TYPES, Article
from coach_rag.retrieval import rrf_fuse
from coach_rag.vector_store import VectorIndex

METHODS = ("bm25", "vector", "hybrid")


@dataclass(frozen=True)
class SearchFilters:
    """Restrict results by publication year (inclusive), study type and excluded PMIDs."""

    min_year: int | None = None
    max_year: int | None = None
    study_types: frozenset[str] | None = None
    exclude: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        unknown = set(self.study_types or ()) - set(STUDY_TYPES)
        if unknown:
            raise ValueError(f"unknown study types {sorted(unknown)}; use {STUDY_TYPES}")

    def matches(self, a: Article) -> bool:
        if a.pmid in self.exclude:
            return False
        if self.study_types is not None and a.study_type not in self.study_types:
            return False
        if self.min_year is not None and (a.year is None or a.year < self.min_year):
            return False
        return not (self.max_year is not None and (a.year is None or a.year > self.max_year))

    def is_empty(self) -> bool:
        return self == SearchFilters()


@dataclass
class EvidenceHit:
    """A retrieved article, its final score and the per-stage scores that produced it."""

    article: Article
    score: float
    stages: dict[str, float] = field(default_factory=dict)


class EmbeddingStore:
    """Per-article embedding cache (``{embedder}.npz``: PMID + text hash -> vector).

    Unlike a whole-corpus fingerprint, adding articles only embeds the new ones, so a
    quick sample, the full corpus and later updates share their embeddings.
    """

    BATCH = 256

    def __init__(self, cache_dir: str | Path | None, embedder_name: str) -> None:
        safe = embedder_name.replace(":", "_").replace("/", "_")
        self.path = Path(cache_dir) / f"{safe}.npz" if cache_dir else None

    @staticmethod
    def key(pmid: str, text: str) -> str:
        return f"{pmid}:{hashlib.sha1(text.encode()).hexdigest()[:12]}"

    def _load(self) -> dict[str, Matrix]:
        if self.path is None or not self.path.exists():
            return {}
        try:
            with np.load(self.path, allow_pickle=False) as z:
                keys, vecs = [str(k) for k in z["keys"]], np.asarray(z["vectors"], np.float64)
        except (OSError, ValueError, KeyError):
            return {}
        return dict(zip(keys, vecs, strict=True))

    def _save(self, store: dict[str, Matrix]) -> None:
        if self.path is None or not store:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(store)
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez(tmp, keys=np.array(keys), vectors=np.stack([store[k] for k in keys]))
        tmp.replace(self.path)

    def matrix(
        self,
        articles: list[Article],
        texts: list[str],
        embedder: Embedder,
        log: Callable[[str], None] | None = None,
    ) -> Matrix:
        """Rows aligned with ``articles``; embeds (and caches) only what is missing."""
        if not articles:
            return np.zeros((0, 1), dtype=np.float64)
        store = self._load()
        keys = [self.key(a.pmid, t) for a, t in zip(articles, texts, strict=True)]
        missing = [i for i, k in enumerate(keys) if k not in store]
        for start in range(0, len(missing), self.BATCH):
            chunk = missing[start : start + self.BATCH]
            vecs = embedder.embed_documents([texts[i] for i in chunk])
            for i, v in zip(chunk, vecs, strict=True):
                store[keys[i]] = v
            self._save(store)
            if log:
                log(f"embedded {min(start + self.BATCH, len(missing))}/{len(missing)}")
        return np.stack([store[k] for k in keys])


class EvidenceIndex:
    """BM25 and vector indexes over the same article list (rows aligned)."""

    def __init__(
        self,
        articles: list[Article],
        embedder: Embedder,
        cache_dir: str | Path | None = None,
        log: Callable[[str], None] | None = None,
    ) -> None:
        self.articles = articles
        self.by_pmid = {a.pmid: a for a in articles}
        texts = [a.text() for a in articles]
        self.bm25 = BM25Index(texts)
        store = EmbeddingStore(cache_dir, embedder.name)
        matrix = store.matrix(articles, texts, embedder, log)
        self.vectors = VectorIndex([a.pmid for a in articles], matrix, embedder)
        self._years = np.array([a.year or 0 for a in articles], dtype=np.int64)
        self._types = np.array([a.study_type for a in articles])
        self._row = {a.pmid: i for i, a in enumerate(articles)}

    def mask(self, filters: SearchFilters | None) -> npt.NDArray[np.bool_]:
        """Boolean row mask for ``filters`` (vectorised: called once per query)."""
        mask = np.ones(len(self.articles), dtype=bool)
        if filters is None or filters.is_empty():
            return mask
        if filters.min_year is not None:
            mask &= self._years >= filters.min_year
        if filters.max_year is not None:
            mask &= (self._years <= filters.max_year) & (self._years > 0)
        if filters.study_types is not None:
            mask &= np.isin(self._types, list(filters.study_types))
        for pmid in filters.exclude:
            if pmid in self._row:
                mask[self._row[pmid]] = False
        return mask

    def _top(
        self, scores: Matrix, mask: npt.NDArray[np.bool_], k: int, positive: bool
    ) -> list[int]:
        idx = np.flatnonzero(mask & (scores > 0) if positive else mask)
        if len(idx) > k:
            part = np.argpartition(-scores[idx], k - 1)[:k]
            idx = idx[part]
        return [int(i) for i in idx[np.lexsort((idx, -scores[idx]))][:k]]

    def search(
        self,
        query: str,
        method: str = "hybrid",
        k: int = 10,
        filters: SearchFilters | None = None,
        pool: int = 100,
        rrf_k: int = 60,
    ) -> list[EvidenceHit]:
        """Top-``k`` articles for ``query`` with ``bm25``, ``vector`` or ``hybrid`` (RRF)."""
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")
        mask = self.mask(filters)
        if method == "bm25":
            s = self.bm25.scores(query)
            return [self._hit(i, s[i], bm25=s[i]) for i in self._top(s, mask, k, True)]
        if method == "vector":
            v = self.vectors.scores(query)
            return [self._hit(i, v[i], vector=v[i]) for i in self._top(v, mask, k, False)]
        s, v = self.bm25.scores(query), self.vectors.scores(query)
        lexical = self._top(s, mask, pool, True)
        dense = self._top(v, mask, pool, False)
        fused = rrf_fuse(
            [[self.articles[i].pmid for i in lexical], [self.articles[i].pmid for i in dense]],
            k=rrf_k,
        )
        out = []
        for pmid, score in fused[:k]:
            i = self._row[pmid]
            out.append(self._hit(i, score, bm25=s[i], vector=v[i], rrf=score))
        return out

    def _hit(self, i: int, score: float, **stages: float) -> EvidenceHit:
        return EvidenceHit(self.articles[i], float(score), {k: float(v) for k, v in stages.items()})

    def get(self, pmids: Collection[str]) -> list[Article]:
        return [self.by_pmid[p] for p in pmids if p in self.by_pmid]
