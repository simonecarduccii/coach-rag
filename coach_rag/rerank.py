"""Re-rankers: a heuristic one (offline, deterministic) and an LLM cross-encoder."""

from __future__ import annotations

import re
from typing import Callable, Protocol

from coach_rag import ollama
from coach_rag.query import ParsedQuery
from coach_rag.retrieval import Hit
from coach_rag.text import tokenize

KIND_INTENTS = ("wellness", "shoe", "goal", "note")


class Reranker(Protocol):
    """Reorders a candidate list for a parsed query."""

    name: str

    def rerank(self, query: ParsedQuery, hits: list[Hit]) -> list[Hit]: ...


def _prior(rank: int, n: int) -> float:
    """Linear prior from the first-stage rank: 1.0 for the top hit, ~0 for the last."""
    return 1.0 - rank / max(n, 1)


class HeuristicReranker:
    """Combines first-stage rank with intent/kind match, recency and term overlap."""

    name = "heuristic"

    def score(self, query: ParsedQuery, hit: Hit, rank: int, n: int) -> float:
        doc, s = hit.doc, _prior(rank, n)
        if doc.kind in query.intents:
            s += 0.6
        if "readiness" in query.intents and doc.date is not None:
            days_ago = (query.today - doc.date).days
            recency = max(0.0, 1 - days_ago / 4)
            s += recency * (0.8 if doc.kind in ("wellness", "workout") else 0.5)
        q_terms = set(tokenize(query.text))
        if q_terms:
            s += 0.5 * len(q_terms & set(tokenize(doc.text))) / len(q_terms)
        return s

    def rerank(self, query: ParsedQuery, hits: list[Hit]) -> list[Hit]:
        scored = [Hit(h.doc, self.score(query, h, i, len(hits))) for i, h in enumerate(hits)]
        return sorted(scored, key=lambda h: -h.score)


RERANK_PROMPT = """You are ranking training records for a running coach.
Question: {question}
Today is {today}.
Record: {doc}

How useful is this record for answering the question? Reply with a single integer
from 0 (irrelevant) to 10 (essential). Reply with the number only."""


def parse_score(text: str) -> float:
    """Extract the first number in an LLM reply, clipped to [0, 10]; 0 if none."""
    m = re.search(r"\d+(?:\.\d+)?", text)
    return min(10.0, max(0.0, float(m.group()))) if m else 0.0


class LLMReranker:
    """Pointwise cross-encoding: the local LLM reads (question, record) and scores it."""

    def __init__(self, model: str = ollama.LLM_MODEL, top_n: int = 15,
                 complete: Callable[[str], str] | None = None) -> None:
        self.model, self.top_n = model, top_n
        self.name = f"llm-{model}"
        self._complete = complete or (lambda p: ollama.generate(p, model=self.model, max_tokens=4))

    def rerank(self, query: ParsedQuery, hits: list[Hit]) -> list[Hit]:
        head, tail = hits[: self.top_n], hits[self.top_n:]
        scored = []
        for i, h in enumerate(head):
            reply = self._complete(RERANK_PROMPT.format(
                question=query.text, today=query.today.isoformat(), doc=h.doc.text))
            # LLM score dominates; the first-stage prior only breaks ties.
            scored.append(Hit(h.doc, parse_score(reply) + 0.01 * _prior(i, len(head))))
        return sorted(scored, key=lambda h: -h.score) + tail


def make_reranker(kind: str = "auto") -> Reranker | None:
    """Factory: ``none``, ``heuristic``, ``llm`` or ``auto`` (LLM if available)."""
    if kind == "none":
        return None
    if kind == "llm" or (kind == "auto" and ollama.is_available(ollama.LLM_MODEL)):
        return LLMReranker()
    return HeuristicReranker()
