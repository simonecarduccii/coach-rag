"""Retrieval evaluation: Recall@5, MRR, nDCG@5/@10 and latency per configuration.

Usage:
    python eval/run_eval.py                       # hash embedder (+ Ollama if reachable)
    python eval/run_eval.py --embedders hash      # fully offline
    python eval/run_eval.py --llm-rerank          # also score the LLM re-ranker (slow)

For the reproducible headline numbers (results.json + chart) use ``python -m bench``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from coach_rag import ollama
from coach_rag.embeddings import Embedder, HashEmbedder, OllamaEmbedder
from coach_rag.evaluation import Config, default_configs, load_questions, markdown_table, run_suite
from coach_rag.loader.intervals_json import load_documents
from coach_rag.rerank import LLMReranker


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval configurations.")
    parser.add_argument("--data", default=str(ROOT / "data" / "synthetic"))
    parser.add_argument("--questions", default=str(ROOT / "eval" / "questions.jsonl"))
    parser.add_argument("--embedders", choices=["auto", "hash", "ollama"], default="auto")
    parser.add_argument("--llm-rerank", action="store_true", help="also evaluate the LLM re-ranker")
    parser.add_argument("--out", default=str(ROOT / "runs"))
    args = parser.parse_args()

    docs = load_documents(args.data)
    questions = load_questions(args.questions)
    embedders: list[Embedder] = [] if args.embedders == "ollama" else [HashEmbedder()]
    if args.embedders == "ollama" or (
        args.embedders == "auto" and ollama.is_available(ollama.EMBED_MODEL)
    ):
        embedders.append(OllamaEmbedder())

    rows = []
    for emb in embedders:
        configs = default_configs()
        if args.llm_rerank and emb is embedders[-1]:  # slow: run it once, on the best embedder
            configs.append(
                Config(f"Hybrid + LLM re-rank ({ollama.LLM_MODEL})", "hybrid", LLMReranker())
            )
        rows += run_suite(docs, questions, emb, configs)

    print(f"{len(docs)} documents, {len(questions)} questions\n")
    print(markdown_table(rows))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"eval-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps(rows, indent=2))
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
