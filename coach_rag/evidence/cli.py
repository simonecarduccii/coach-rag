"""``python -m coach_rag.evidence`` - fetch, index, ask, eval.

fetch   download corpus + eval set from PubMed / Europe PMC (``--from-snapshot`` to
        re-download exactly the committed PMID lists)
index   embed the corpus (cached in index/evidence/)
ask     answer a question with verified PMID citations (``--athlete ctx.json``)
eval    tune on dev (once), report on test: Recall@10, MRR, nDCG@10, faithfulness
"""

from __future__ import annotations

import argparse
import functools
import json
import sys
from pathlib import Path
from typing import Any

from coach_rag import ollama
from coach_rag.embeddings import make_embedder
from coach_rag.evidence import evaluate as ev
from coach_rag.evidence.answer import (
    ExtractiveGenerator,
    GroundedGenerator,
    LexicalSupportJudge,
    LLMGenerator,
    LLMSupportJudge,
    make_generator,
    make_judge,
)
from coach_rag.evidence.coach import (
    DEFAULT_PORT,
    EXAMPLE_CONTEXT,
    CoachContext,
    coach,
    format_report,
    load_context,
    rewrite_query,
)
from coach_rag.evidence.collect import EvalQuestion, load_evalset, make_collector
from coach_rag.evidence.corpus import STUDY_TYPES, load_articles
from coach_rag.evidence.engine import (
    DEFAULT_CORPUS,
    DEFAULT_INDEX,
    REPO_ROOT,
    EvidenceEngine,
    Settings,
)
from coach_rag.evidence.http import HttpError
from coach_rag.evidence.rerank import LLMReranker, ScoreCache, make_reranker
from coach_rag.evidence.search import EvidenceHit, EvidenceIndex
from coach_rag.ollama import OllamaError

EVAL_DIR = REPO_ROOT / "eval" / "evidence"
EVALSET = REPO_ROOT / "data" / "pubmed" / "evalset.jsonl"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="coach_rag.evidence", description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    f = sub.add_parser("fetch", help="download corpus and eval set (PubMed, Europe PMC)")
    f.add_argument("--from-snapshot", action="store_true")
    f.add_argument("--max-reviews", type=int, default=260)
    f.add_argument(
        "--quick",
        action="store_true",
        help="no Europe PMC calls: eval set from the reviews already in the reference cache",
    )

    for name in ("index", "ask", "coach", "eval", "eval-coach"):
        s = sub.add_parser(name)
        s.add_argument("--corpus", default=str(DEFAULT_CORPUS))
        s.add_argument("--index-dir", default=str(DEFAULT_INDEX))
        s.add_argument("--embedder", choices=["auto", "ollama", "hash"], default="auto")
        if name == "coach":
            s.add_argument("--question", required=True)
            s.add_argument(
                "--port",
                type=int,
                default=DEFAULT_PORT,
                help="Running Coach port on 127.0.0.1 (default 8765)",
            )
            s.add_argument(
                "--example",
                action="store_true",
                help="use examples/athlete_context.json even if the server is up",
            )
        if name in ("ask", "coach"):
            if name == "ask":
                s.add_argument("question")
                s.add_argument("--athlete", help="JSON file with the athlete context (dict)")
            s.add_argument("--min-year", type=int)
            s.add_argument("--max-year", type=int)
            s.add_argument("--study-type", action="append", choices=STUDY_TYPES)
            s.add_argument("-k", type=int, default=None)
            if name == "ask":
                s.add_argument("--hints", action="store_true", help="add athlete search hints")
                s.add_argument("--drop-unsupported", action="store_true")
            s.add_argument("--reranker", choices=["auto", "llm", "none"], default="auto")
            s.add_argument(
                "--generator", choices=["auto", "grounded", "llm", "extractive"], default="auto"
            )
            s.add_argument("--judge", choices=["auto", "llm", "lexical"], default="auto")
            s.add_argument("--json", action="store_true", help="print the JSON result")
        if name == "eval-coach":
            s.add_argument("--questions", default=str(EVAL_DIR / "coach_questions.json"))
            s.add_argument("--out", default=str(EVAL_DIR / "coach_results.json"))
            s.add_argument("--reranker", choices=["auto", "llm", "none"], default="auto")
            s.add_argument("--judge", choices=["auto", "llm", "lexical"], default="auto")
            s.add_argument("--limit", type=int, default=0, help="first N questions only")
        if name == "eval":
            s.add_argument("--evalset", default=str(EVALSET))
            s.add_argument("--split", choices=["dev", "test"], default="test")
            s.add_argument("--tune", action="store_true", help="re-run the dev grid search")
            s.add_argument("--no-rerank", action="store_true")
            s.add_argument(
                "--faithfulness",
                type=int,
                default=0,
                metavar="N",
                help="also judge cited answers for N test questions",
            )
            s.add_argument("--out", default=str(EVAL_DIR / "results.json"))
            s.add_argument(
                "--tuned",
                default=str(EVAL_DIR / "tuned.json"),
                help="where dev-tuned settings are read/written",
            )
    return p


def _engine(args: argparse.Namespace) -> EvidenceEngine:
    return EvidenceEngine.load(
        args.corpus, args.index_dir, args.embedder, args.reranker, args.generator, args.judge
    )


def cmd_ask(args: argparse.Namespace) -> int:
    athlete: dict[str, Any] = {}
    if args.athlete:
        athlete = json.loads(Path(args.athlete).read_text())
    engine = _engine(args)
    res = engine.ask(
        args.question,
        athlete,
        min_year=args.min_year,
        max_year=args.max_year,
        study_types=args.study_type,
        k=args.k,
        use_hints=args.hints,
        drop_unsupported=args.drop_unsupported,
    ).to_dict()
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    print(f"Q: {res['question']}\n")
    for s in res["sentences"]:
        mark = {True: "OK ", False: "?? ", None: "   "}[s["supported"]]
        print(f"{mark}{s['text']}")
    f = res["faithfulness"]
    print(
        f"\nSupported cited sentences: {'n/a' if f is None else f'{f:.0%}'}"
        f"  (generator={res['models']['generator']}, judge={res['models']['judge']})"
    )
    print("Sources:")
    for src in res["sources"]:
        print(f"  PMID {src['pmid']} ({src['year']}, {src['study_type']}) {src['title'][:90]}")
    return 0


def cmd_coach(args: argparse.Namespace) -> int:
    if args.example:
        data = json.loads(EXAMPLE_CONTEXT.read_text())
        context = CoachContext(data, "example", f"contesto di ESEMPIO {EXAMPLE_CONTEXT.name}")
    else:
        context = load_context(args.port)
    engine = _engine(args)
    result, query = coach(
        engine,
        args.question,
        context,
        min_year=args.min_year,
        max_year=args.max_year,
        study_types=args.study_type,
        k=args.k,
    )
    if args.json:
        out = result.to_dict() | {"context_source": context.source, "search_query": query}
        print(json.dumps(out, indent=2, ensure_ascii=False))
    else:
        print(format_report(result, context, query))
    return 0


def cmd_eval_coach(args: argparse.Namespace) -> int:
    """Decision form vs plain answer on held-out coaching questions (invented contexts).

    Same retrieval for every system and context (one search query per question, no
    context hints, re-rank scores cached); answers are
    judged in English, before any translation; nothing is dropped so all claims count.
    """
    questions, contexts = ev.load_coach_questions(args.questions, REPO_ROOT)
    if args.limit:
        questions = questions[: args.limit]
    engine = EvidenceEngine.load(
        args.corpus, args.index_dir, args.embedder, args.reranker, "extractive", args.judge
    )
    engine.translate = None
    use_llm = ollama.is_available(ollama.LLM_MODEL)
    queries: dict[str, str] = {}

    def run(generator: Any, form: str) -> Any:
        def answer(question: str, data: dict[str, Any]) -> Any:
            if question not in queries:
                queries[question] = rewrite_query(question, []) if use_llm else question
            engine.generator = generator
            result, _ = coach(
                engine,
                question,
                CoachContext(data, "example", ""),
                rewrite=lambda q, s: queries[q],
                drop_unsupported=False,
                use_hints=False,  # same retrieval for every context and system
                form=form,
            )
            return result

        return answer

    plan: list[tuple[str, Any, str]] = [("extractive (no LLM)", ExtractiveGenerator(), "answer")]
    if use_llm:
        plan = [
            ("free LLM, decision form", LLMGenerator(), "decision"),
            ("grounded, decision form", GroundedGenerator(), "decision"),
            ("grounded, answer form", GroundedGenerator(), "answer"),
        ]
    rows = [
        ev.evaluate_coach_form(run(gen, form), questions, contexts, name).summary()
        for name, gen, form in plan
    ]
    out = {
        "questions": len(questions),
        "contexts": list(contexts),
        "judge": engine.judge.name,
        "search_queries": queries,
        "rows": rows,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    cols = ["config", "answers", "cited_sentences", "faithfulness", "answers_with_support"]
    print(ev.markdown_table(rows, [*cols, "decision_unclear_rate"]))
    for r in rows:
        if "decisions" in r:
            print(r["config"], r["decisions"])
    return 0


def _tuned(
    args: argparse.Namespace, index: EvidenceIndex, reranker: LLMReranker | None
) -> dict[str, Any]:
    path = Path(args.tuned)
    if path.exists() and not args.tune:
        tuned: dict[str, Any] = json.loads(path.read_text())
        return tuned
    dev = load_evalset(args.evalset, "dev")
    print(f"tuning on dev ({len(dev)} reviews)")
    tuned = ev.tune_on_dev(index, dev, reranker)
    tuned["n_dev"] = len(dev)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tuned, indent=1) + "\n")
    return tuned


def cmd_eval(args: argparse.Namespace) -> int:
    emb = make_embedder(args.embedder)
    index = EvidenceIndex(load_articles(args.corpus), emb, args.index_dir, log=print)
    rerank_on = not args.no_rerank and ollama.is_available(ollama.LLM_MODEL)
    reranker = (
        LLMReranker(cache=ScoreCache(Path(args.index_dir) / "rerank_cache.json"))
        if rerank_on
        else None
    )
    tuned = _tuned(args, index, reranker)
    questions = load_evalset(args.evalset, args.split)
    rrf = int(tuned["rrf_k"])
    configs = [
        ev.RetrievalConfig("BM25 only (baseline)", "bm25"),
        ev.RetrievalConfig("Vectors only (baseline)", "vector"),
        ev.RetrievalConfig("Hybrid BM25+vectors (RRF)", "hybrid", rrf_k=rrf),
    ]
    if reranker is not None and "depth" in tuned:
        configs.append(
            ev.RetrievalConfig(
                f"Hybrid + LLM re-rank ({ollama.LLM_MODEL})",
                "hybrid",
                True,
                rrf,
                int(tuned["depth"]),
                float(tuned["weight"]),
            )
        )
    print(
        f"evaluating {len(questions)} {args.split} reviews, {len(index.articles)} articles, "
        f"embedder={emb.name}"
    )
    results = ev.evaluate(index, questions, configs, reranker)
    rows = [r.summary() for r in results]
    comparisons = {}
    best = results[-1]
    for base in results[:2]:
        for target in results[2:]:
            comparisons[f"{target.name} vs {base.name}"] = {
                m: ev.paired_bootstrap(target, base, m) for m in ("recall@10", "mrr", "ndcg@10")
            }
    out: dict[str, Any] = {
        "split": args.split,
        "n_questions": len(questions),
        "n_articles": len(index.articles),
        "embedder": emb.name,
        "tuned_on_dev": tuned,
        "retrieval": rows,
        "paired_bootstrap": comparisons,
    }
    print(
        ev.markdown_table(
            rows, ["config", "n", "recall@10", "mrr", "ndcg@10", "recall@100", "latency_ms_mean"]
        )
    )
    if args.faithfulness:
        out["faithfulness"], out["judge_calibration"] = _faithfulness(
            args, index, questions, best, reranker, configs
        )
        print(
            ev.markdown_table(
                out["faithfulness"],
                [
                    "config",
                    "answers",
                    "cited_sentences",
                    "faithfulness",
                    "faithfulness_lexical",
                    "citation_coverage",
                    "invalid_citation_rate",
                    "answers_with_support",
                ],
            )
        )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out}")
    return 0


def _retrieve(
    index: EvidenceIndex, cfg: ev.RetrievalConfig, reranker: LLMReranker | None, q: EvalQuestion
) -> list[EvidenceHit]:
    return ev.run_query(index, q, cfg, reranker, k=30)


def _faithfulness(
    args: argparse.Namespace,
    index: EvidenceIndex,
    questions: list[Any],
    best: Any,
    reranker: LLMReranker | None,
    configs: list[ev.RetrievalConfig],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Faithfulness rows (baseline vs ours) and judge calibration rows."""
    import random

    subset = sorted(questions, key=lambda q: int(q.review_pmid))
    random.Random(7).shuffle(subset)
    subset = subset[: args.faithfulness]
    use_llm = ollama.is_available(ollama.LLM_MODEL)
    free: Any = LLMGenerator() if use_llm else make_generator("extractive")
    grounded: Any = GroundedGenerator() if use_llm else make_generator("extractive")
    judge = LLMSupportJudge() if use_llm else make_judge("lexical")
    cfg_by = {c.name: c for c in configs}
    plan = [(configs[0].name, free), (best.name, free), (best.name, grounded)]
    if not use_llm:
        plan = plan[:2]
    rows = []
    for name, generator in plan:
        cfg = cfg_by[name]
        res = ev.evaluate_faithfulness(
            functools.partial(_retrieve, index, cfg, reranker),
            subset,
            generator,
            judge,
            f"{name} -> {generator.name}",
        )
        rows.append(res.summary())
    calibration = [
        ev.judge_calibration(index.articles, j, n=20) for j in (judge, LexicalSupportJudge())
    ]
    return rows, calibration


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "fetch":
            if args.quick:
                make_collector(
                    REPO_ROOT,
                    quick=True,
                    cached_only=True,
                    max_reviews=args.max_reviews,
                ).build()
            else:
                make_collector(REPO_ROOT, max_reviews=args.max_reviews).build(args.from_snapshot)
            return 0
        if args.command == "index":
            emb = make_embedder(args.embedder)
            idx = EvidenceIndex(load_articles(args.corpus), emb, args.index_dir, log=print)
            print(f"indexed {len(idx.articles)} articles with {emb.name} in {args.index_dir}")
            return 0
        if args.command == "ask":
            return cmd_ask(args)
        if args.command == "coach":
            return cmd_coach(args)
        if args.command == "eval-coach":
            return cmd_eval_coach(args)
        return cmd_eval(args)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (OllamaError, HttpError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3


__all__ = ["Settings", "build_parser", "main", "make_reranker"]
