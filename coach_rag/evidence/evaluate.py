"""Evaluation on held-out systematic reviews.

Query = the review's stated objective; gold = the primary studies it cites (Europe PMC
reference list); every query is filtered to ``year <= review year`` (the review could not
include later studies) for all systems alike. Settings are chosen on ``dev``; the README
reports ``test`` only.
"""

from __future__ import annotations

import json
import random
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from coach_rag.evidence.answer import (
    DECISION_LABELS,
    EvidenceAnswer,
    Generator,
    LexicalSupportJudge,
    SupportJudge,
    conclusion,
    verify,
)
from coach_rag.evidence.collect import EvalQuestion
from coach_rag.evidence.corpus import Article
from coach_rag.evidence.rerank import LLMReranker
from coach_rag.evidence.search import EvidenceHit, EvidenceIndex, SearchFilters
from coach_rag.metrics import ndcg_at_k, recall_at_k, reciprocal_rank

Log = Callable[[str], None]


@dataclass
class RetrievalConfig:
    name: str
    method: str
    rerank: bool = False
    rrf_k: int = 60
    depth: int = 30
    weight: float = 1.0


def filters_for(q: EvalQuestion) -> SearchFilters:
    return SearchFilters(max_year=q.review_year, exclude=frozenset({q.review_pmid}))


def run_query(
    index: EvidenceIndex,
    q: EvalQuestion,
    cfg: RetrievalConfig,
    reranker: LLMReranker | None = None,
    k: int = 100,
) -> list[EvidenceHit]:
    hits = index.search(
        q.question, cfg.method, k, filters_for(q), pool=max(100, k), rrf_k=cfg.rrf_k
    )
    if cfg.rerank:
        if reranker is None:
            raise ValueError(f"config {cfg.name!r} needs a reranker")
        reranker.depth, reranker.weight = cfg.depth, cfg.weight
        hits = reranker.rerank(q.question, hits)
    return hits


def query_metrics(ranked: Sequence[str], gold: Sequence[str]) -> dict[str, float]:
    return {
        "recall@10": recall_at_k(ranked, gold, 10),
        "mrr": reciprocal_rank(ranked, gold),
        "ndcg@10": ndcg_at_k(ranked, gold, 10),
        "recall@100": recall_at_k(ranked, gold, 100),
    }


@dataclass
class ConfigResult:
    name: str
    per_query: dict[str, dict[str, float]] = field(default_factory=dict)
    latency_ms: list[float] = field(default_factory=list)

    def mean(self, metric: str) -> float:
        vals = [m[metric] for m in self.per_query.values()]
        return statistics.fmean(vals) if vals else 0.0

    def summary(self) -> dict[str, Any]:
        lat = sorted(self.latency_ms)
        return {
            "config": self.name,
            "n": len(self.per_query),
            **{m: round(self.mean(m), 4) for m in ("recall@10", "mrr", "ndcg@10", "recall@100")},
            "latency_ms_mean": round(statistics.fmean(lat), 1) if lat else 0.0,
            "latency_ms_p95": round(lat[int(0.95 * (len(lat) - 1))], 1) if lat else 0.0,
        }


def evaluate(
    index: EvidenceIndex,
    questions: Sequence[EvalQuestion],
    configs: Sequence[RetrievalConfig],
    reranker: LLMReranker | None = None,
    log: Log = print,
) -> list[ConfigResult]:
    results = []
    for cfg in configs:
        res = ConfigResult(cfg.name)
        if cfg.method != "bm25":  # time query embedding in every config (no warm cache)
            getattr(index.vectors.embedder, "_query_cache", {}).clear()
        for i, q in enumerate(questions, 1):
            t0 = time.perf_counter()
            hits = run_query(index, q, cfg, reranker)
            res.latency_ms.append((time.perf_counter() - t0) * 1000)
            res.per_query[q.review_pmid] = query_metrics([h.article.pmid for h in hits], q.gold)
            if cfg.rerank and i % 10 == 0:
                log(f"  {cfg.name}: {i}/{len(questions)}")
                if reranker is not None:
                    reranker.cache.save()
        if reranker is not None:
            reranker.cache.save()
        log(
            f"{cfg.name}: "
            + ", ".join(f"{k}={v}" for k, v in res.summary().items() if k != "config")
        )
        results.append(res)
    return results


def paired_bootstrap(
    a: ConfigResult, b: ConfigResult, metric: str, n: int = 2000, seed: int = 0
) -> dict[str, float]:
    """Mean difference a-b with a 95% CI and the share of resamples where a <= b."""
    keys = sorted(set(a.per_query) & set(b.per_query))
    diffs = [a.per_query[k][metric] - b.per_query[k][metric] for k in keys]
    if not diffs:
        return {"diff": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_not_better": 1.0}
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return {
        "diff": round(statistics.fmean(diffs), 4),
        "ci_low": round(means[int(0.025 * n)], 4),
        "ci_high": round(means[int(0.975 * n) - 1], 4),
        "p_not_better": round(sum(m <= 0 for m in means) / n, 4),
    }


def tune_on_dev(
    index: EvidenceIndex,
    dev: Sequence[EvalQuestion],
    reranker: LLMReranker | None,
    rrf_grid: Sequence[int] = (10, 30, 60, 100),
    depth_grid: Sequence[int] = (10, 20, 30),
    weight_grid: Sequence[float] = (0.0, 0.5, 1.0, 2.0, 4.0),
    metric: str = "ndcg@10",
    log: Log = print,
) -> dict[str, Any]:
    """Grid search on dev only: RRF constant first, then re-rank depth and mix weight."""
    scores = {}
    for rk in rrf_grid:
        res = evaluate(
            index, dev, [RetrievalConfig(f"hybrid rrf_k={rk}", "hybrid", rrf_k=rk)], log=log
        )
        scores[rk] = res[0].mean(metric)
    best_rrf = max(rrf_grid, key=lambda r: (scores[r], -abs(r - 60)))
    out: dict[str, Any] = {"metric": metric, "rrf_k": best_rrf, "rrf_scores": scores}
    if reranker is None:
        return out
    grid = {}
    for depth in depth_grid:
        for w in weight_grid:
            cfg = RetrievalConfig("tune", "hybrid", True, best_rrf, depth, w)
            res = evaluate(index, dev, [cfg], reranker, log=lambda _: None)
            grid[f"depth={depth},weight={w}"] = res[0].mean(metric)
            log(f"dev depth={depth} weight={w}: {metric}={grid[f'depth={depth},weight={w}']:.4f}")
    best = max(grid, key=lambda key: grid[key])
    depth_s, weight_s = (part.split("=")[1] for part in best.split(","))
    out |= {"depth": int(depth_s), "weight": float(weight_s), "rerank_scores": grid}
    return out


# --- citation faithfulness --------------------------------------------------------------


def answer_question(question: str) -> str:
    """Eval questions are review objectives ("To assess ..."): turn them into a request."""
    q = question.strip().rstrip(".")
    return f"What does the research show regarding the following: {q}?"


@dataclass
class FaithfulnessResult:
    name: str
    answers: list[EvidenceAnswer] = field(default_factory=list)
    lexical: list[float] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        sents = [s for a in self.answers for s in a.sentences]
        cited = [s for s in sents if s.pmids or s.invalid_pmids]
        claims = [
            s for s in sents if not s.text.lower().startswith(("for this athlete", "per questo"))
        ]
        useful = sum(any(s.pmids and s.supported for s in a.sentences) for a in self.answers)
        supported = [s for s in cited if s.supported]
        invalid = sum(len(s.invalid_pmids) for s in sents)
        n_cit = sum(len(s.pmids) + len(s.invalid_pmids) for s in sents)
        return {
            "config": self.name,
            "answers": len(self.answers),
            "sentences": len(sents),
            "cited_sentences": len(cited),
            "faithfulness": round(len(supported) / len(cited), 4) if cited else None,
            "faithfulness_lexical": round(statistics.fmean(self.lexical), 4)
            if self.lexical
            else None,
            "citation_coverage": round(len(cited) / len(claims), 4) if claims else None,
            "invalid_citation_rate": round(invalid / n_cit, 4) if n_cit else 0.0,
            # answers that keep at least one supported cited sentence after filtering
            "answers_with_support": useful,
        }


def evaluate_faithfulness(
    retrieve: Callable[[EvalQuestion], list[EvidenceHit]],
    questions: Sequence[EvalQuestion],
    generator: Generator,
    judge: SupportJudge,
    name: str,
    k: int = 6,
    log: Log = print,
) -> FaithfulnessResult:
    """Generate an answer per question from ``retrieve``'s top-``k`` and judge each citation."""
    res = FaithfulnessResult(name)
    lexical = LexicalSupportJudge()
    for i, q in enumerate(questions, 1):
        hits = retrieve(q)[:k]
        question = answer_question(q.question)
        draft = generator.write(question, hits, "")
        text, sentences = verify(draft, hits, judge)
        res.answers.append(EvidenceAnswer(text, sentences, hits, generator.name, judge.name))
        _, lex = verify(draft, hits, lexical)
        lex_cited = [s for s in lex if s.pmids or s.invalid_pmids]
        if lex_cited:
            res.lexical.append(sum(bool(s.supported) for s in lex_cited) / len(lex_cited))
        if i % 5 == 0:
            log(f"  faithfulness {name}: {i}/{len(questions)}")
    log(f"{name}: {res.summary()}")
    return res


def markdown_table(rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> str:
    head = "| " + " | ".join(columns) + " |\n|" + "---|" * len(columns) + "\n"
    body = "\n".join(
        "| " + " | ".join("" if r.get(c) is None else str(r.get(c)) for c in columns) + " |"
        for r in rows
    )
    return head + body


def judge_calibration(
    articles: Sequence[Article], judge: SupportJudge, n: int = 20, seed: int = 0
) -> dict[str, Any]:
    """Sanity check of a support judge on claims with a known answer.

    Positive: an abstract's own conclusion sentence, judged against that abstract.
    Negative: the conclusion of another random abstract, judged against the first one.
    A judge that fails this cannot be trusted for faithfulness numbers.
    """
    rng = random.Random(seed)
    pool = [a for a in articles if len(conclusion(a)) > 40 and conclusion(a) != a.title]
    picks = rng.sample(pool, min(n, len(pool) // 2))
    others = [a for a in pool if a not in picks]
    tp = tn = 0
    for a in picks:
        tp += judge.judge(conclusion(a), [a])[0]
        tn += not judge.judge(conclusion(rng.choice(others)), [a])[0]
    k = len(picks)
    return {
        "judge": judge.name,
        "pairs": k,
        "true_positive_rate": round(tp / k, 3) if k else None,
        "true_negative_rate": round(tn / k, 3) if k else None,
        "accuracy": round((tp + tn) / (2 * k), 3) if k else None,
    }


# --- decision form on coaching questions -------------------------------------------------


def load_coach_questions(
    path: str | Path, root: str | Path
) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Questions and named (invented) athlete contexts; ``override`` replaces top-level keys."""
    spec = json.loads(Path(path).read_text())
    contexts: dict[str, dict[str, Any]] = {}
    for name, c in spec["contexts"].items():
        data = json.loads((Path(root) / c["file"]).read_text()) if c.get("file") else {}
        data.update(c.get("override", {}))
        contexts[name] = data
    return list(spec["questions"]), contexts


@dataclass
class CoachFormResult:
    """Faithfulness of the reasons plus what was decided, per athlete context."""

    name: str
    faith: FaithfulnessResult
    decisions: list[tuple[str, str]] = field(default_factory=list)  # (context, label)

    def summary(self) -> dict[str, Any]:
        out = self.faith.summary()
        if self.decisions:
            labels = [*DECISION_LABELS, "unclear"]
            out["decisions"] = {
                ctx: {lab: sum(c == ctx and x == lab for c, x in self.decisions) for lab in labels}
                for ctx in dict.fromkeys(c for c, _ in self.decisions)
            }
            unclear = sum(x == "unclear" for _, x in self.decisions)
            out["decision_unclear_rate"] = round(unclear / len(self.decisions), 4)
        return out


def evaluate_coach_form(
    answer: Callable[[str, dict[str, Any]], Any],
    questions: Sequence[str],
    contexts: dict[str, dict[str, Any]],
    name: str,
    log: Log = print,
) -> CoachFormResult:
    """Run ``answer(question, context) -> EngineResult`` on every question x context."""
    res = CoachFormResult(name, FaithfulnessResult(name))
    n, i = len(questions) * len(contexts), 0
    for ctx_name, data in contexts.items():
        for q in questions:
            r = answer(q, data)
            res.faith.answers.append(r.answer)
            if r.decision is not None:
                res.decisions.append((ctx_name, r.decision.label))
            i += 1
            log(f"  coach {name}: {i}/{n}")
    log(f"{name}: {res.summary()}")
    return res
