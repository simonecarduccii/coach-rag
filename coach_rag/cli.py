"""Command line: ``python -m coach_rag ask "..." --data DIR`` and ``python -m coach_rag demo``."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

from coach_rag.answer import make_generator
from coach_rag.embeddings import make_embedder
from coach_rag.loader.intervals_json import LoaderError, load_documents
from coach_rag.ollama import OllamaError
from coach_rag.pipeline import CoachRAG
from coach_rag.rerank import make_reranker

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNTHETIC_DIR = REPO_ROOT / "data" / "synthetic"
DEMO_QUESTIONS = [
    "Am I ready for a tempo run tomorrow?",
    "How did my long runs trend this month?",
    "Which shoes have the most km?",
]


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--embedder", choices=["auto", "ollama", "hash"], default="auto")
    p.add_argument("--reranker", choices=["auto", "llm", "heuristic", "none"], default="auto")
    p.add_argument("--generator", choices=["auto", "llm", "extractive"], default="auto")
    p.add_argument("-k", type=int, default=5, help="number of sources to keep")
    p.add_argument(
        "--today",
        type=date.fromisoformat,
        default=None,
        help="reference date for 'tomorrow'/'this month' (default: last record)",
    )
    p.add_argument("--index-dir", default=str(REPO_ROOT / "index"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="coach_rag", description="RAG over a running log.")
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.add_argument("--data", required=True, help="folder with Intervals.icu-shaped JSON")
    _add_common(ask)
    demo = sub.add_parser("demo", help="run sample questions on the synthetic dataset")
    _add_common(demo)
    return parser


def run_question(rag: CoachRAG, question: str, k: int) -> str:
    """Format one answer with its sources for the terminal."""
    ans = rag.ask(question, k)
    lines = [f"Q: {question}", "", ans.text, "", "Sources:"]
    lines += [
        f"  [{h.doc.id}] {h.doc.text[:110]}{'...' if len(h.doc.text) > 110 else ''}"
        for h in ans.hits
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI; returns 0 on success, 2 for data errors, 3 if Ollama fails."""
    args = build_parser().parse_args(argv)
    data_dir = Path(args.data) if args.command == "ask" else SYNTHETIC_DIR
    if args.command == "demo" and not data_dir.exists():
        print("error: synthetic data missing, run `python data/generate.py` first", file=sys.stderr)
        return 2
    try:
        docs = load_documents(data_dir)
    except LoaderError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    embedder = make_embedder(args.embedder)
    reranker = make_reranker(args.reranker)
    generator = make_generator(args.generator)
    questions = [args.question] if args.command == "ask" else DEMO_QUESTIONS
    try:
        rag = CoachRAG.build(docs, embedder, reranker, generator, args.index_dir, args.today)
        print(
            f"# {len(docs)} documents | embedder={embedder.name} | "
            f"reranker={getattr(reranker, 'name', 'none')} | generator={generator.name} | "
            f"today={rag.today}\n"
        )
        print("\n\n".join(run_question(rag, q, args.k) for q in questions))
    except OllamaError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    return 0
