"""Retrieval evaluation: Recall@5, MRR, nDCG@5/@10 and latency per configuration."""

from __future__ import annotations

import json
import statistics
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coach_rag.answer import ExtractiveGenerator
from coach_rag.documents import Document
from coach_rag.embeddings import Embedder
from coach_rag.metrics import ndcg_at_k, recall_at_k, reciprocal_rank
from coach_rag.pipeline import CoachRAG
from coach_rag.rerank import HeuristicReranker, Reranker


class EvalError(ValueError):
    """Raised when the evaluation questions file is missing or malformed."""


@dataclass
class Config:
    """One row of the results table."""

    label: str
    method: str
    reranker: Reranker | None = None
    use_filters: bool = True


def default_configs() -> list[Config]:
    """The ablation ladder reported in the README."""
    return [
        Config("BM25", "bm25"),
        Config("Vector", "vector"),
        Config("Hybrid (RRF)", "hybrid"),
        Config("Hybrid, no metadata filters", "hybrid", use_filters=False),
        Config("Hybrid + heuristic re-rank", "hybrid", HeuristicReranker()),
    ]


def load_questions(path: str | Path) -> list[dict[str, Any]]:
    """Read a JSONL file of ``{"question": str, "relevant": [doc ids]}`` records."""
    p = Path(path)
    if not p.is_file():
        raise EvalError(f"questions file not found: {p}")
    rows: list[dict[str, Any]] = []
    for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise EvalError(f"{p}:{n}: invalid JSON ({exc})") from exc
        if not isinstance(row, dict) or "question" not in row or not row.get("relevant"):
            raise EvalError(f"{p}:{n}: expected an object with 'question' and 'relevant'")
        rows.append(row)
    return rows


def evaluate(rag: CoachRAG, questions: Iterable[dict[str, Any]], cfg: Config) -> dict[str, float]:
    """Run every question through one configuration and average the metrics."""
    rag.reranker = cfg.reranker
    recalls, rrs, ndcg5s, ndcg10s, latencies = [], [], [], [], []
    for q in questions:
        t0 = time.perf_counter()
        _, hits = rag.retrieve(q["question"], k=10, method=cfg.method, use_filters=cfg.use_filters)
        latencies.append((time.perf_counter() - t0) * 1000)
        ranked = [h.doc.id for h in hits]
        relevant = set(q["relevant"])
        recalls.append(recall_at_k(ranked, relevant, 5))
        rrs.append(reciprocal_rank(ranked, relevant))
        ndcg5s.append(ndcg_at_k(ranked, relevant, 5))
        ndcg10s.append(ndcg_at_k(ranked, relevant, 10))
    if not latencies:
        raise EvalError("no questions to evaluate")
    lat = sorted(latencies)
    return {
        "recall@5": statistics.mean(recalls),
        "mrr": statistics.mean(rrs),
        "ndcg@5": statistics.mean(ndcg5s),
        "ndcg@10": statistics.mean(ndcg10s),
        "latency_ms_mean": statistics.mean(lat),
        "latency_ms_p95": lat[min(len(lat) - 1, int(0.95 * len(lat)))],
    }


def run_suite(
    docs: list[Document],
    questions: list[dict[str, Any]],
    embedder: Embedder,
    configs: list[Config] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate every configuration for one embedder; one result row per configuration."""
    t0 = time.perf_counter()
    rag = CoachRAG.build(docs, embedder, None, ExtractiveGenerator(), cache_dir=None)
    index_s = time.perf_counter() - t0
    return [
        {"embedder": embedder.name, "config": cfg.label, "index_build_s": index_s}
        | evaluate(rag, questions, cfg)
        for cfg in (configs if configs is not None else default_configs())
    ]


def markdown_table(rows: list[dict[str, Any]]) -> str:
    """Render result rows as the Markdown table used in the README."""
    lines = [
        "| Embedder | Configuration | Recall@5 | MRR | nDCG@5 | nDCG@10 | Latency mean (ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['embedder']} | {r['config']} | {r['recall@5']:.3f} | {r['mrr']:.3f} | "
        f"{r['ndcg@5']:.3f} | {r['ndcg@10']:.3f} | {r['latency_ms_mean']:.1f} |"
        for r in rows
    ]
    return "\n".join(lines)
