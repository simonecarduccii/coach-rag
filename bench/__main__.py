"""One-command benchmark: ``python -m bench`` writes bench/results.json and docs/benchmark.png.

Fully deterministic: fixed seeds, synthetic data, fixed questions. The hash embedder
always runs; nomic-embed-text runs only when a local Ollama server has it (otherwise
the row is skipped and the reason is recorded in the JSON).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

from coach_rag import ollama
from coach_rag.embeddings import Embedder, HashEmbedder, OllamaEmbedder
from coach_rag.evaluation import load_questions, markdown_table, run_suite
from coach_rag.loader.intervals_json import load_documents

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
HEADLINE = "Hybrid + heuristic re-rank"
NOT_IN_REPO = "not present in this repository (benchmarked in its own repo)"


def _embedders(choice: str) -> tuple[list[Embedder], list[str]]:
    """Embedders to run, plus human-readable notes for the ones skipped."""
    embedders: list[Embedder] = [] if choice == "ollama" else [HashEmbedder()]
    notes: list[str] = []
    if choice in ("auto", "ollama"):
        if ollama.is_available(ollama.EMBED_MODEL):
            embedders.append(OllamaEmbedder())
        else:
            notes.append(
                f"ollama-{ollama.EMBED_MODEL}: skipped, Ollama not reachable at "
                f"{ollama.DEFAULT_URL} or model not pulled"
            )
    return embedders, notes


def plot(rows: list[dict[str, Any]], before: dict[str, Any] | None, path: Path) -> None:
    """Grouped bars: headline configuration per embedder, before vs after."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit("matplotlib is required for the chart: pip install matplotlib") from exc

    metrics = ["recall@5", "mrr", "ndcg@5"]
    series: list[tuple[str, list[float]]] = []
    before_rows = {r["embedder"]: r for r in (before or {}).get("coach_rag", {}).get("rows", [])}
    for r in rows:
        if r["config"] != HEADLINE:
            continue
        b = before_rows.get(r["embedder"]) if before_rows else None
        if b is not None:
            series.append((f"{r['embedder']} before", [b[m] for m in metrics]))
        series.append((f"{r['embedder']} after", [r[m] for m in metrics]))

    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=120)
    width = 0.8 / max(len(series), 1)
    colors = ["#b8c4d6", "#2f5d9e", "#e6c9a8", "#c2621b"]
    for i, (label, values) in enumerate(series):
        xs = [x + (i - (len(series) - 1) / 2) * width for x in range(len(metrics))]
        bars = ax.bar(xs, values, width, label=label, color=colors[i % len(colors)])
        ax.bar_label(bars, fmt="%.3f", fontsize=7, padding=2)
    ax.set_xticks(range(len(metrics)), ["Recall@5", "MRR", "nDCG@5"])
    ax.set_ylim(0.5, 1.02)
    ax.set_ylabel("score, 34 questions (axis starts at 0.5)")
    ax.set_title(f"coach-rag retrieval: {HEADLINE}")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench", description=__doc__)
    parser.add_argument("--embedders", choices=["auto", "hash", "ollama"], default="auto")
    parser.add_argument("--data", default=str(ROOT / "data" / "synthetic"))
    parser.add_argument("--questions", default=str(ROOT / "eval" / "questions.jsonl"))
    parser.add_argument("--out", default=str(ROOT / "bench" / "results.json"))
    parser.add_argument("--before", default=str(ROOT / "bench" / "results_before.json"))
    parser.add_argument("--chart", default=str(ROOT / "docs" / "benchmark.png"))
    parser.add_argument("--no-chart", action="store_true")
    args = parser.parse_args(argv)

    random.seed(SEED)
    np.random.seed(SEED)

    docs = load_documents(args.data)
    questions = load_questions(args.questions)
    embedders, notes = _embedders(args.embedders)
    rows = [row for emb in embedders for row in run_suite(docs, questions, emb)]

    result = {
        "seed": SEED,
        "coach_rag": {"documents": len(docs), "questions": len(questions), "rows": rows},
        "boheme_scout": NOT_IN_REPO,
        "langgraph_agent_pipeline": NOT_IN_REPO,
        "skipped": notes,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")

    print(f"{len(docs)} documents, {len(questions)} questions\n")
    print(markdown_table(rows))
    for note in notes:
        print(f"note: {note}", file=sys.stderr)
    print(f"\nwrote {out}")
    if not args.no_chart:
        before_path = Path(args.before)
        before = json.loads(before_path.read_text()) if before_path.is_file() else None
        plot(rows, before, Path(args.chart))
        print(f"wrote {args.chart}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
