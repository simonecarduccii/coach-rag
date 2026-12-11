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

import functools
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from coach_rag import ollama
from coach_rag.embeddings import Embedder, make_embedder
from coach_rag.evidence.answer import (
    DECISION_LABELS_IT,
    Decision,
    EvidenceAnswer,
    ExtractiveGenerator,
    Generator,
    SupportJudge,
    make_generator,
    make_judge,
    parse_decision,
    question_language,
    translate_sentences,
    verify,
)
from coach_rag.evidence.athlete import AthleteContext
from coach_rag.evidence.corpus import Article, load_articles
from coach_rag.evidence.rerank import Reranker, make_reranker
from coach_rag.evidence.search import EvidenceHit, EvidenceIndex, SearchFilters

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = REPO_ROOT / "data" / "pubmed" / "corpus.jsonl"
DEFAULT_INDEX = REPO_ROOT / "index" / "evidence"
QUICK_CORPUS = REPO_ROOT / "data" / "pubmed-quick" / "corpus.jsonl"


def resolve_corpus(corpus: str | Path, quick: Path = QUICK_CORPUS) -> Path:
    """Use the quick corpus while the full one has not been downloaded yet."""
    path = Path(corpus)
    if not path.exists() and path == DEFAULT_CORPUS and quick.exists():
        print(f"note: {path} not found, using the quick corpus {quick}", file=sys.stderr)
        return quick
    return path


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
    language: str = "English"
    answer_en: str = ""  # the verified English text when ``answer`` was translated
    decision: Decision | None = None  # form="decision" only
    decision_text: str = ""  # the decision line in the language of the question

    @property
    def reasons_supported(self) -> bool:
        """At least one cited reason survived verification."""
        return any(s.pmids and s.supported for s in self.answer.sentences)

    def decision_dict(self) -> dict[str, Any] | None:
        if self.decision is None:
            return None
        return {
            "label": self.decision.label,
            "text": self.decision_text or self.decision.text,
            "text_en": self.decision.text,
            "reasons_supported": self.reasons_supported,
        }

    def to_dict(self) -> dict[str, Any]:
        ans = self.answer
        head = f"{self.decision_text or self.decision.text}\n" if self.decision else ""
        head_en = f"{self.decision.text}\n" if self.decision else ""
        return {
            "question": self.question,
            "answer": head + ans.text,
            "decision": self.decision_dict(),
            "language": self.language,
            "answer_en": head_en + (self.answer_en or ans.text),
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
        translate: Callable[[str], str] | None = None,
    ) -> None:
        self.index, self.reranker = index, reranker
        self.generator, self.judge = generator, judge
        self.settings = settings or Settings()
        # LLM completion used to translate verified sentences (None: answer stays English)
        self.translate = translate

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
        articles = load_articles(resolve_corpus(corpus))
        emb = make_embedder(embedder) if isinstance(embedder, str) else embedder
        gen = make_generator(generator)
        translate = None
        if not isinstance(gen, ExtractiveGenerator):
            translate = functools.partial(ollama.generate, max_tokens=600)
        return cls(
            EvidenceIndex(articles, emb, index_dir),
            make_reranker(reranker, index_dir),
            gen,
            make_judge(judge),
            settings,
            translate,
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
        search_query: str | None = None,
        form: str = "answer",
    ) -> EngineResult:
        """Answer ``question`` with cited, verified sentences for the given athlete context.

        ``form="decision"`` puts a decision line first (yes / no / yes but reduced, with
        amounts); it carries no citation, the reasons after it are verified as usual.
        """
        ctx = AthleteContext.from_dict(athlete, today)
        filters = make_filters(min_year, max_year, study_types)
        hints = ctx.hints() if use_hints else []
        # search_query: e.g. an English rewrite of an Italian question (the corpus is English)
        query = " ".join([search_query or question, *hints])
        hits = self.retrieve(query, filters, k)
        draft = self.generator.write(question, hits, ctx.prompt_block(), form)
        decision = None
        if form == "decision":
            decision, draft = parse_decision(draft)
        text, sentences = verify(draft, hits, self.judge, drop_unsupported)
        # Verification runs on the English text (same language as the abstracts); only the
        # sentences that survived are translated for the reader.
        language, answer_en, decision_text = question_language(question), "", ""
        if language != "English" and self.translate is not None:
            kept = [s.text for s in sentences if s.supported is not False or not drop_unsupported]
            extra = [decision.detail] if decision and decision.detail else []
            out = translate_sentences(kept + extra, language, self.translate)
            answer_en, text = text, " ".join(out[: len(kept)])
            if decision and language == "Italian":
                decision_text = _decision_italian(decision, out[len(kept) :])
        answer = EvidenceAnswer(text, sentences, hits, self.generator.name, self.judge.name)
        return EngineResult(
            question, answer, filters, hints, language, answer_en, decision, decision_text
        )


def _decision_italian(decision: Decision, detail: list[str]) -> str:
    if decision.label == "unclear":
        return "Decisione: non chiara."
    head = f"Decisione: {DECISION_LABELS_IT[decision.label]}"
    return f"{head}: {detail[0].rstrip('.')}." if detail else f"{head}."


_ENGINE: EvidenceEngine | None = None


def ask(question: str, athlete: Mapping[str, Any] | None = None, **kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper with a process-wide engine; returns the JSON dict."""
    global _ENGINE  # noqa: PLW0603 - lazy singleton: the index takes seconds to load
    if _ENGINE is None:
        _ENGINE = EvidenceEngine.load()
    return _ENGINE.ask(question, athlete, **kwargs).to_dict()
