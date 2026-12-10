"""Re-rankers: a heuristic one (offline, deterministic) and an LLM cross-encoder."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Protocol

from coach_rag import ollama
from coach_rag.documents import Document
from coach_rag.query import INTENT_WORDS, ParsedQuery
from coach_rag.retrieval import Hit
from coach_rag.text import tokenize


class Reranker(Protocol):
    """Reorders a candidate list for a parsed query."""

    name: str

    def rerank(self, query: ParsedQuery, hits: list[Hit]) -> list[Hit]: ...


def matches_intent(doc: Document, intents: set[str]) -> bool:
    """True if the record kind is asked for, or a note is tagged with an intent's keyword."""
    if doc.kind in intents:
        return True
    tags = doc.metadata.get("tags") or []
    return any(tag in INTENT_WORDS.get(intent, ()) for intent in intents for tag in tags)


def _prior(rank: int, n: int) -> float:
    """Linear prior from the first-stage rank: 1.0 for the top hit, ~0 for the last."""
    return 1.0 - rank / max(n, 1)


class HeuristicReranker:
    """Combines first-stage rank with cheap, domain-aware signals.

    Signals: the record kind matches an intent (shoe question -> shoe records), recency
    for readiness questions, closeness to the day the question is anchored on, undated
    records demoted in time-scoped questions, metadata order for superlatives ("most
    km"), and query-term overlap. Weights are hand-set; see the README limitations.
    """

    name = "heuristic"

    def __init__(
        self,
        kind_weight: float = 0.6,
        recency_weight: float = 0.8,
        anchor_weight: float = 0.5,
        undated_penalty: float = 0.5,
        rank_by_weight: float = 0.6,
        overlap_weight: float = 0.5,
    ) -> None:
        self.kind_weight, self.recency_weight = kind_weight, recency_weight
        self.anchor_weight, self.undated_penalty = anchor_weight, undated_penalty
        self.rank_by_weight, self.overlap_weight = rank_by_weight, overlap_weight

    def score(self, query: ParsedQuery, hit: Hit, rank: int, n: int) -> float:
        """Score one candidate; ``rank``/``n`` give its first-stage position."""
        doc, s = hit.doc, _prior(rank, n)
        if matches_intent(doc, query.intents):
            s += self.kind_weight
        if doc.date is None:
            # "Am I ready tomorrow?" is about recent days, not about the shoe catalogue.
            if query.filters.is_time_scoped() and doc.kind not in query.intents:
                s -= self.undated_penalty
        elif "readiness" in query.intents:
            days_ago = (query.today - doc.date).days
            recency = max(0.0, 1 - days_ago / 4)
            s += recency * (self.recency_weight if doc.kind in ("wellness", "workout") else 0.5)
        elif query.anchor is not None:
            distance = abs((query.anchor - doc.date).days)
            s += self.anchor_weight * max(0.0, 1 - distance / 7)
        q_terms = set(tokenize(query.text))
        if q_terms:
            s += self.overlap_weight * len(q_terms & set(tokenize(doc.text))) / len(q_terms)
        return s

    def _rank_by_bonus(self, query: ParsedQuery, hits: list[Hit]) -> dict[str, float]:
        """Bonus in [0, weight] by the order of ``query.rank_by`` among intent-matching hits."""
        key = query.rank_by
        if key is None:
            return {}
        values = [
            (float(h.doc.metadata[key]), h.doc.id)
            for h in hits
            if isinstance(h.doc.metadata.get(key), (int, float))
            and (not query.intents or h.doc.kind in query.intents)
        ]
        values.sort(reverse=True)
        n = len(values)
        return {doc_id: self.rank_by_weight * (1 - i / n) for i, (_, doc_id) in enumerate(values)}

    def rerank(self, query: ParsedQuery, hits: list[Hit]) -> list[Hit]:
        """Return ``hits`` re-scored and sorted best-first."""
        bonus = self._rank_by_bonus(query, hits)
        scored = [
            Hit(h.doc, self.score(query, h, i, len(hits)) + bonus.get(h.doc.id, 0.0))
            for i, h in enumerate(hits)
        ]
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

    def __init__(
        self,
        model: str = ollama.LLM_MODEL,
        top_n: int = 15,
        complete: Callable[[str], str] | None = None,
    ) -> None:
        self.model, self.top_n = model, top_n
        self.name = f"llm-{model}"
        self._complete = complete or (lambda p: ollama.generate(p, model=self.model, max_tokens=4))

    def rerank(self, query: ParsedQuery, hits: list[Hit]) -> list[Hit]:
        head, tail = hits[: self.top_n], hits[self.top_n :]
        scored = []
        for i, h in enumerate(head):
            reply = self._complete(
                RERANK_PROMPT.format(
                    question=query.text, today=query.today.isoformat(), doc=h.doc.text
                )
            )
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
