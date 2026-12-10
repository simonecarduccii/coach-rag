"""Retrieval evaluation: recall@5, MRR, nDCG@10 and latency per configuration.

Usage:
    python eval/run_eval.py                       # hash embedder (+ Ollama if reachable)
    python eval/run_eval.py --embedders hash      # fully offline
    python eval/run_eval.py --llm-rerank          # also score the LLM re-ranker (slow)
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from coach_rag import ollama  # noqa: E402
from coach_rag.answer import ExtractiveGenerator  # noqa: E402
from coach_rag.embeddings import HashEmbedder, OllamaEmbedder  # noqa: E402
from coach_rag.loader.intervals_json import load_documents  # noqa: E402
from coach_rag.metrics import ndcg_at_k, recall_at_k, reciprocal_rank  # noqa: E402
from coach_rag.pipeline import CoachRAG  # noqa: E402
from coach_rag.rerank import HeuristicReranker, LLMReranker, Reranker  # noqa: E402


@dataclass
class Config:
    """One row of the results table."""

    label: str
    method: str
    reranker: Reranker | None = None
    use_filters: bool = True


def evaluate(rag: CoachRAG, questions: list[dict], cfg: Config) -> dict[str, float]:
    """Run every question through one configuration and average the metrics."""
    rag.reranker = cfg.reranker
    recalls, rrs, ndcgs, latencies = [], [], [], []
    for q in questions:
        t0 = time.perf_counter()
        _, hits = rag.retrieve(q["question"], k=10, method=cfg.method, use_filters=cfg.use_filters)
        latencies.append((time.perf_counter() - t0) * 1000)
        ranked = [h.doc.id for h in hits]
        recalls.append(recall_at_k(ranked, q["relevant"], 5))
        rrs.append(reciprocal_rank(ranked, q["relevant"]))
        ndcgs.append(ndcg_at_k(ranked, q["relevant"], 10))
    lat = sorted(latencies)
    return {"recall@5": statistics.mean(recalls), "mrr": statistics.mean(rrs),
            "ndcg@10": statistics.mean(ndcgs), "latency_ms_mean": statistics.mean(lat),
            "latency_ms_p95": lat[min(len(lat) - 1, int(0.95 * len(lat)))]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval configurations.")
    parser.add_argument("--data", default=str(ROOT / "data" / "synthetic"))
    parser.add_argument("--questions", default=str(ROOT / "eval" / "questions.jsonl"))
    parser.add_argument("--embedders", default="auto", help="hash, ollama, or auto (hash + ollama if up)")
    parser.add_argument("--llm-rerank", action="store_true", help="also evaluate the LLM re-ranker")
    parser.add_argument("--out", default=str(ROOT / "runs"))
    args = parser.parse_args()

    docs = load_documents(args.data)
    questions = [json.loads(line) for line in Path(args.questions).read_text().splitlines() if line]
    embedders = [HashEmbedder()]
    if args.embedders == "ollama" or (args.embedders == "auto" and ollama.is_available(ollama.EMBED_MODEL)):
        embedders = [OllamaEmbedder()] if args.embedders == "ollama" else embedders + [OllamaEmbedder()]

    configs = [
        Config("BM25", "bm25"),
        Config("Vector", "vector"),
        Config("Hybrid (RRF)", "hybrid"),
        Config("Hybrid, no metadata filters", "hybrid", use_filters=False),
        Config("Hybrid + heuristic re-rank", "hybrid", HeuristicReranker()),
    ]
    if args.llm_rerank:
        configs.append(Config(f"Hybrid + LLM re-rank ({ollama.LLM_MODEL})", "hybrid", LLMReranker()))

    rows = []
    print(f"{len(docs)} documents, {len(questions)} questions\n")
    print("| Embedder | Configuration | Recall@5 | MRR | nDCG@10 | Latency mean (ms) | p95 (ms) |")
    print("|---|---|---|---|---|---|---|")
    for emb in embedders:
        t0 = time.perf_counter()
        rag = CoachRAG.build(docs, emb, None, ExtractiveGenerator(), cache_dir=None)
        index_s = time.perf_counter() - t0
        for cfg in configs:
            if cfg.reranker is not None and isinstance(cfg.reranker, LLMReranker) and emb is not embedders[-1]:
                continue  # the LLM re-ranker is slow: run it once, on the best embedder
            m = evaluate(rag, questions, cfg)
            rows.append({"embedder": emb.name, "config": cfg.label, "index_build_s": index_s, **m})
            print(f"| {emb.name} | {cfg.label} | {m['recall@5']:.3f} | {m['mrr']:.3f} | "
                  f"{m['ndcg@10']:.3f} | {m['latency_ms_mean']:.1f} | {m['latency_ms_p95']:.1f} |",
                  flush=True)
        print(f"<!-- {emb.name}: index build {index_s:.2f}s for {len(docs)} docs -->")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"eval-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(rows, indent=2))
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
