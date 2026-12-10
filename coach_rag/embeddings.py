"""Embedders: Ollama nomic-embed-text for real use, a hashing embedder for tests."""

from __future__ import annotations

import hashlib
from typing import Protocol

import numpy as np

from coach_rag import ollama
from coach_rag.text import tokenize


class Embedder(Protocol):
    """Anything that maps texts to L2-normalised vectors."""

    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=-1, keepdims=True)
    return m / np.where(norms == 0, 1.0, norms)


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
        grams = [w[i:i + 3] for w in words if not w[0].isdigit() for i in range(max(1, len(w) - 2))]
        return [f"w:{w}" for w in words] + [f"c:{g}" for g in grams]

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim)
        for feat in self._features(text):
            h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
            vec[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _normalize(np.array([self._embed(t) for t in texts]).reshape(len(texts), self.dim))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class OllamaEmbedder:
    """nomic-embed-text via a local Ollama server, with the model's task prefixes."""

    def __init__(self, model: str = ollama.EMBED_MODEL, base_url: str = ollama.DEFAULT_URL,
                 batch_size: int = 32) -> None:
        self.model, self.base_url, self.batch_size = model, base_url, batch_size
        self.name = f"ollama-{model}"

    def _embed(self, texts: list[str]) -> np.ndarray:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = ollama.post_json("/api/embed", {"model": self.model,
                                                   "input": texts[i:i + self.batch_size]},
                                    self.base_url)
            out.extend(resp["embeddings"])
        return _normalize(np.array(out, dtype=float))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed([f"search_document: {t}" for t in texts])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([f"search_query: {text}"])[0]


def make_embedder(kind: str = "auto") -> Embedder:
    """Factory: ``hash``, ``ollama`` or ``auto`` (Ollama if reachable, else hash)."""
    if kind == "hash":
        return HashEmbedder()
    if kind == "ollama" or (kind == "auto" and ollama.is_available(ollama.EMBED_MODEL)):
        return OllamaEmbedder()
    return HashEmbedder()
