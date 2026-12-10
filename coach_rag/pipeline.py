"""End-to-end pipeline: parse -> filter -> retrieve -> re-rank -> generate."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from coach_rag.answer import Answer, Generator
from coach_rag.documents import Document
from coach_rag.embeddings import Embedder
from coach_rag.query import ParsedQuery, parse_query
from coach_rag.rerank import Reranker
from coach_rag.retrieval import Hit, Retriever


def latest_date(docs: list[Document]) -> date:
    """Most recent dated record, used as "today" for relative dates."""
    dated = [d.date for d in docs if d.date is not None]
    return max(dated) if dated else date.today()


@dataclass
class CoachRAG:
    """Wires the components together; each stage is swappable for tests and eval."""

    retriever: Retriever
    reranker: Reranker | None
    generator: Generator
    today: date

    @classmethod
    def build(
        cls,
        docs: list[Document],
        embedder: Embedder,
        reranker: Reranker | None,
        generator: Generator,
        cache_dir: str | Path | None = "index",
        today: date | None = None,
    ) -> CoachRAG:
        return cls(
            Retriever(docs, embedder, cache_dir), reranker, generator, today or latest_date(docs)
        )

    def retrieve(
        self,
        question: str,
        k: int = 5,
        method: str = "hybrid",
        use_filters: bool = True,
        candidates: int = 20,
    ) -> tuple[ParsedQuery, list[Hit]]:
        """First-stage retrieval (+ optional re-ranking) of the top-``k`` documents."""
        parsed = parse_query(question, self.today)
        filters = parsed.filters if use_filters else None
        hits = self.retriever.search(question, method, max(k, candidates), filters)
        if self.reranker is not None:
            hits = self.reranker.rerank(parsed, hits)
        return parsed, hits[:k]

    def ask(self, question: str, k: int = 5) -> Answer:
        """Answer a question with citations to the retrieved documents."""
        parsed, hits = self.retrieve(question, k)
        return self.generator.generate(parsed, hits)
