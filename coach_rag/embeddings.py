"""Embedders: Ollama nomic-embed-text for real use, a hashing embedder for tests."""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np
import numpy.typing as npt

from coach_rag import ollama
from coach_rag.text import tokenize

Matrix = npt.NDArray[np.float64]
"""Float matrix (n x dim) or vector (dim,) of embeddings."""


class Embedder(Protocol):
    """Anything that maps texts to L2-normalised vectors."""

    name: str

    def embed_documents(self, texts: list[str]) -> Matrix: ...

    def embed_query(self, text: str) -> Matrix: ...


def _normalize(m: Matrix) -> Matrix:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return np.asarray(m / np.where(norms == 0, 1.0, norms), dtype=np.float64)


class HashEmbedder:
    """Deterministic, offline "embedding": feature hashing of words and char trigrams.

    It has no semantics beyond surface overlap, which makes it a good stand-in for
    tests and a lower bound for what a real embedding model should beat.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    def _features(self, text: str) -> list[str]:
        words = tokenize(text)
        grams = [
            w[i : i + 3] for w in words if not w[0].isdigit() for i in range(max(1, len(w) - 2))
        ]
        return [f"w:{w}" for w in words] + [f"c:{g}" for g in grams]

    def _embed(self, text: str) -> Matrix:
        vec = np.zeros(self.dim, dtype=np.float64)
        for feat in self._features(text):
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return vec

    def embed_documents(self, texts: list[str]) -> Matrix:
        """One L2-normalised row per text."""
        rows = np.array([self._embed(t) for t in texts], dtype=np.float64)
        return _normalize(rows.reshape(len(texts), self.dim))

    def embed_query(self, text: str) -> Matrix:
        """Embed a single query (same space as documents)."""
        return _normalize(self._embed(text))


class OllamaEmbedder:
    """nomic-embed-text via a local Ollama server, with the model's task prefixes."""

    def __init__(
        self,
        model: str = ollama.EMBED_MODEL,
        base_url: str = ollama.DEFAULT_URL,
        batch_size: int = 32,
    ) -> None:
        self.model, self.base_url, self.batch_size = model, base_url, batch_size
        self.name = f"ollama-{model}"
        self._query_cache: dict[str, Matrix] = {}

    def _embed(self, texts: list[str]) -> Matrix:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = ollama.post_json(
                "/api/embed",
                {"model": self.model, "input": texts[i : i + self.batch_size]},
                self.base_url,
            )
            batch = resp.get("embeddings")
            if not isinstance(batch, list) or len(batch) != len(texts[i : i + self.batch_size]):
                raise ollama.OllamaError(
                    f"unexpected /api/embed response from model {self.model!r}: "
                    "missing or wrong-sized 'embeddings'"
                )
            out.extend(batch)
        return _normalize(np.array(out, dtype=np.float64))

    def embed_documents(self, texts: list[str]) -> Matrix:
        """Embed documents with nomic's ``search_document:`` task prefix."""
        return self._embed([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> Matrix:
        """Embed a query with nomic's ``search_query:`` task prefix."""
        if text not in self._query_cache:  # eval runs embed the same query per config
            self._query_cache[text] = np.asarray(
                self._embed([f"search_query: {text}"])[0], dtype=np.float64
            )
        return self._query_cache[text]


def make_embedder(kind: str = "auto") -> Embedder:
    """Factory: ``hash``, ``ollama`` or ``auto`` (Ollama if reachable, else hash)."""
    if kind == "hash":
        return HashEmbedder()
    if kind == "ollama" or (kind == "auto" and ollama.is_available(ollama.EMBED_MODEL)):
        return OllamaEmbedder()
    return HashEmbedder()
