"""Public interface for Running Coach: one call, local only, JSON-serialisable result.

    from coach_rag.evidence.engine import EvidenceEngine
    engine = EvidenceEngine.load()                      # corpus + cached index
    result = engine.ask("How long should a marathon taper be?",
                        athlete={"fitness": {"CTL": 55, "ATL": 70, "TSB": -15}},
                        max_year=2025, study_types=["meta_analysis", "rct"])
    result.to_dict()   # answer, per-sentence support verdicts, sources with PMID/URL

The athlete dict is used for the prompt (and, if ``use_hints``, to add search topics); it
is never written to disk or logged.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from coach_rag.embeddings import Embedder, make_embedder
from coach_rag.evidence.answer import (
    EvidenceAnswer,
    Generator,
    SupportJudge,
    make_generator,
    make_judge,
    verify,
)
from coach_rag.evidence.athlete import AthleteContext
from coach_rag.evidence.corpus import Article, load_articles
from coach_rag.evidence.rerank import Reranker, make_reranker
from coach_rag.evidence.search import EvidenceHit, EvidenceIndex, SearchFilters

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = REPO_ROOT / "data" / "pubmed" / "corpus.jsonl"
DEFAULT_INDEX = REPO_ROOT / "index" / "evidence"


@dataclass
class Settings:
    """Retrieval settings; the defaults are the ones selected on the dev split."""

    method: str = "hybrid"
    k: int = 6  # sources passed to the generator
    candidates: int = 30  # first-stage depth handed to the re-ranker
    pool: int = 100
    rrf_k: int = 60


def make_filters(
    min_year: int | None = None,
    max_year: int | None = None,
    study_types: Iterable[str] | None = None,
    exclude: Iterable[str] = (),
) -> SearchFilters:
    return SearchFilters(
        min_year,
        max_year,
        frozenset(study_types) if study_types else None,
        frozenset(exclude),
    )


def hit_to_dict(h: EvidenceHit) -> dict[str, Any]:
    a = h.article
    return {
        "pmid": a.pmid,
        "title": a.title,
        "year": a.year,
        "journal": a.journal,
        "study_type": a.study_type,
        "url": a.url,
        "score": round(h.score, 4),
    }


@dataclass
class EngineResult:
    """What ``ask`` returns; ``to_dict`` is the stable JSON contract for Running Coach."""

    question: str
    answer: EvidenceAnswer
    filters: SearchFilters
    hints: list[str]

    def to_dict(self) -> dict[str, Any]:
        ans = self.answer
        return {
            "question": self.question,
            "answer": ans.text,
            "sentences": [
                {
                    "text": s.text,
                    "pmids": s.pmids,
                    "supported": s.supported,
                    "score": None if s.score is None else round(s.score, 3),
                    "invalid_pmids": s.invalid_pmids,
                }
                for s in ans.sentences
            ],
            "faithfulness": ans.faithfulness,
            "citations": ans.citations,
            "sources": [hit_to_dict(h) for h in ans.hits],
            "filters": {
                "min_year": self.filters.min_year,
                "max_year": self.filters.max_year,
                "study_types": sorted(self.filters.study_types or []),
            },
            "search_hints": self.hints,
            "models": {"generator": ans.generator, "judge": ans.judge},
        }


class EvidenceEngine:
    """Retrieve -> re-rank -> generate with PMID citations -> verify each cited sentence."""

    def __init__(
        self,
        index: EvidenceIndex,
        reranker: Reranker | None,
        generator: Generator,
        judge: SupportJudge,
        settings: Settings | None = None,
    ) -> None:
        self.index, self.reranker = index, reranker
        self.generator, self.judge = generator, judge
        self.settings = settings or Settings()

    @classmethod
    def load(
        cls,
        corpus: str | Path = DEFAULT_CORPUS,
        index_dir: str | Path | None = DEFAULT_INDEX,
        embedder: str | Embedder = "auto",
        reranker: str = "auto",
        generator: str = "auto",
        judge: str = "auto",
        settings: Settings | None = None,
    ) -> EvidenceEngine:
        """Load the corpus and (cached) index; ``auto`` uses Ollama when it is reachable."""
        articles = load_articles(corpus)
        emb = make_embedder(embedder) if isinstance(embedder, str) else embedder
        return cls(
            EvidenceIndex(articles, emb, index_dir),
            make_reranker(reranker, index_dir),
            make_generator(generator),
            make_judge(judge),
            settings,
        )

    @classmethod
    def from_articles(
        cls, articles: list[Article], embedder: Embedder, **kwargs: Any
    ) -> EvidenceEngine:
        """Build in memory (tests, notebooks)."""
        return cls(EvidenceIndex(articles, embedder), **kwargs)

    def retrieve(
        self, query: str, filters: SearchFilters | None = None, k: int | None = None
    ) -> list[EvidenceHit]:
        s = self.settings
        k = k or s.k
        hits = self.index.search(
            query, s.method, max(k, s.candidates), filters, pool=s.pool, rrf_k=s.rrf_k
        )
        if self.reranker is not None:
            hits = self.reranker.rerank(query, hits)
        return hits[:k]

    def ask(
        self,
        question: str,
        athlete: Mapping[str, Any] | None = None,
        *,
        min_year: int | None = None,
        max_year: int | None = None,
        study_types: Iterable[str] | None = None,
        k: int | None = None,
        use_hints: bool = False,
        drop_unsupported: bool = False,
        today: date | None = None,
    ) -> EngineResult:
        """Answer ``question`` with cited, verified sentences for the given athlete context."""
        ctx = AthleteContext.from_dict(athlete, today)
        filters = make_filters(min_year, max_year, study_types)
        hints = ctx.hints() if use_hints else []
        query = " ".join([question, *hints])
        hits = self.retrieve(query, filters, k)
        draft = self.generator.write(question, hits, ctx.prompt_block())
        text, sentences = verify(draft, hits, self.judge, drop_unsupported)
        answer = EvidenceAnswer(text, sentences, hits, self.generator.name, self.judge.name)
        return EngineResult(question, answer, filters, hints)


_ENGINE: EvidenceEngine | None = None


def ask(question: str, athlete: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper with a process-wide engine; returns the JSON dict."""
    global _ENGINE  # noqa: PLW0603 - lazy singleton: the index takes seconds to load
    if _ENGINE is None:
        _ENGINE = EvidenceEngine.load()
    return _ENGINE.ask(question, athlete, **kwargs).to_dict()
