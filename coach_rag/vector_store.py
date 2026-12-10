"""Local vector index: a numpy matrix cached on disk, cosine similarity search."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from coach_rag.documents import Document
from coach_rag.embeddings import Embedder, Matrix


def fingerprint(docs: list[Document], embedder_name: str) -> str:
    """Hash of embedder + document ids/texts; changes whenever re-embedding is needed."""
    h = hashlib.sha256(embedder_name.encode())
    for d in docs:
        h.update(d.id.encode())
        h.update(d.text.encode())
    return h.hexdigest()[:16]


def _load_cache(npy: Path, meta: Path, ids: list[str]) -> Matrix | None:
    """Cached matrix if both files exist, match ``ids`` and are readable; else ``None``.

    A corrupt or stale cache is not an error: the caller simply re-embeds.
    """
    if not (npy.exists() and meta.exists()):
        return None
    try:
        if json.loads(meta.read_text()) != ids:
            return None
        matrix = np.load(npy, allow_pickle=False)
    except (OSError, ValueError):  # JSONDecodeError is a ValueError
        return None
    if matrix.shape[0] != len(ids):
        return None
    return np.asarray(matrix, dtype=np.float64)


class VectorIndex:
    """Dense index over documents (rows aligned with the document list)."""

    def __init__(self, ids: list[str], matrix: Matrix, embedder: Embedder) -> None:
        self.ids, self.matrix, self.embedder = ids, matrix, embedder

    @classmethod
    def build(
        cls, docs: list[Document], embedder: Embedder, cache_dir: str | Path | None = None
    ) -> VectorIndex:
        """Embed ``docs`` or load the cached matrix from ``cache_dir`` if it matches."""
        ids = [d.id for d in docs]
        path = None
        if cache_dir is not None:
            safe = embedder.name.replace(":", "_").replace("/", "_")
            path = Path(cache_dir) / f"{safe}-{fingerprint(docs, embedder.name)}"
            npy, meta = path.with_suffix(".npy"), path.with_suffix(".json")
            cached = _load_cache(npy, meta, ids)
            if cached is not None:
                return cls(ids, cached, embedder)
        matrix = (
            embedder.embed_documents([d.text for d in docs])
            if docs
            else np.zeros((0, 1), dtype=np.float64)
        )
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path.with_suffix(".npy"), matrix)
            path.with_suffix(".json").write_text(json.dumps(ids))
        return cls(ids, matrix, embedder)

    def scores(self, query: str) -> Matrix:
        """Cosine similarity of the query with every document."""
        if not len(self.ids):
            return np.zeros(0, dtype=np.float64)
        return np.asarray(self.matrix @ self.embedder.embed_query(query), dtype=np.float64)
