"""Tokenisation shared by BM25, the fake embedder and the heuristic re-ranker."""

from __future__ import annotations

import re

# Keep dates (2026-11-14), paces (4:45) and decimals (10.2) as single tokens.
_TOKEN = re.compile(r"[a-z0-9]+(?:[-:.][a-z0-9]+)*")

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "but",
        "by",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "i",
        "in",
        "is",
        "it",
        "its",
        "me",
        "my",
        "of",
        "on",
        "or",
        "so",
        "than",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "which",
        "who",
        "will",
        "with",
        "you",
        "your",
        "am",
        "any",
        "been",
        "should",
    ]
)


def stem(token: str) -> str:
    """Very light English stemmer: enough to match runs/run, intervals/interval."""
    if any(c.isdigit() for c in token):
        return token
    if len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
        if len(token) > 2 and token[-1] == token[-2]:  # running -> runn -> run
            token = token[:-1]
        return token
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    """Lowercase, split into tokens, drop stopwords and stem."""
    tokens = _TOKEN.findall(text.lower())
    return [stem(t) for t in tokens if not (drop_stopwords and t in STOPWORDS)]
