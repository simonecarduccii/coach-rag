"""Daily use: read the athlete context from the local Running Coach server and answer.

    python -m coach_rag.evidence coach \
        --question "Con il mio HRV sotto la baseline, faccio il lungo di domenica?"

- The context comes from ``GET http://127.0.0.1:<port>/api/data`` (Running Coach). Only
  loopback hosts are accepted, the response stays in memory and is never written anywhere.
- If the server does not answer, ``examples/athlete_context.json`` (invented values) is
  used instead, and the output says so.
- Questions may be in Italian: a local LLM rewrites them into an English search query
  (the corpus is English), the answer comes back in the language of the question.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from coach_rag import ollama
from coach_rag.evidence.athlete import AthleteContext
from coach_rag.evidence.engine import REPO_ROOT, EngineResult, EvidenceEngine

DEFAULT_PORT = 8765
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
EXAMPLE_CONTEXT = REPO_ROOT / "examples" / "athlete_context.json"

REWRITE_PROMPT = """Rewrite the question of a runner as a short English search query for \
PubMed abstracts (5 to 12 words, key concepts only, no personal numbers, no quotes).
Context signals (may be empty): {signals}

Question: {question}

Search query:"""


class ContextError(RuntimeError):
    """The Running Coach server could not provide a usable context."""


def fetch_context(
    port: int = DEFAULT_PORT,
    host: str = "127.0.0.1",
    timeout: float = 15.0,
    opener: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """The athlete dict from Running Coach's ``/api/data`` on this machine only."""
    if host not in LOCAL_HOSTS:
        raise ValueError(f"refusing non-local host {host!r}: the athlete context stays on this Mac")
    netloc = f"[{host}]:{port}" if ":" in host else f"{host}:{port}"
    req = urllib.request.Request(f"http://{netloc}/api/data")
    req.add_header("Host", f"127.0.0.1:{port}")  # Running Coach accepts local Host headers
    try:
        with (opener or urllib.request.urlopen)(req, timeout=timeout) as resp:
            data = json.loads(resp.read())
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        raise ContextError(f"Running Coach not reachable on {netloc}: {exc}") from exc
    if not isinstance(data, dict):
        raise ContextError(f"unexpected /api/data payload ({type(data).__name__})")
    return data


@dataclass
class CoachContext:
    data: dict[str, Any]
    source: str  # "running-coach" or "example"
    note: str


def load_context(
    port: int = DEFAULT_PORT,
    example: Path = EXAMPLE_CONTEXT,
    fetch: Callable[[int], dict[str, Any]] = fetch_context,
) -> CoachContext:
    """Live context if the server answers, else the invented example (and say so)."""
    try:
        return CoachContext(
            fetch(port), "running-coach", f"contesto da Running Coach (porta {port})"
        )
    except (ContextError, ValueError) as exc:
        data = json.loads(example.read_text())
        return CoachContext(
            data,
            "example",
            f"Running Coach non risponde ({exc}); uso il contesto di ESEMPIO {example.name} "
            "(valori inventati)",
        )


def rewrite_query(
    question: str, signals: list[str], complete: Callable[[str], str] | None = None
) -> str:
    """English search query for ``question``; falls back to the question itself."""
    run = complete or (lambda p: ollama.generate(p, max_tokens=40))
    try:
        out = run(REWRITE_PROMPT.format(signals="; ".join(signals) or "(none)", question=question))
    except ollama.OllamaError:
        return question
    line = next((ln for ln in out.strip().splitlines() if ln.strip()), "")
    line = re.sub(r"^(search query:|query:)\s*", "", line.strip(), flags=re.IGNORECASE)
    line = line.strip().strip("\"'`").strip()
    return line if 2 <= len(line.split()) <= 25 else question


def coach(
    engine: EvidenceEngine,
    question: str,
    context: CoachContext,
    rewrite: Callable[[str, list[str]], str] | None = None,
    **ask_kwargs: Any,
) -> tuple[EngineResult, str]:
    """Answer ``question`` for the athlete in ``context``; returns (result, search query)."""
    ctx = AthleteContext.from_dict(context.data)
    query = (rewrite or rewrite_query)(question, ctx.signals())
    ask_kwargs.setdefault("drop_unsupported", True)
    ask_kwargs.setdefault("use_hints", True)
    ask_kwargs.setdefault("form", "decision")
    result = engine.ask(question, context.data, search_query=query, **ask_kwargs)
    return result, query


def format_report(result: EngineResult, context: CoachContext, query: str) -> str:
    """Terminal output in Italian: decision first, then the reasons (athlete signals and
    verified, cited findings), then the sources."""
    d = result.to_dict()
    ctx = AthleteContext.from_dict(context.data)
    lines = [f"Domanda: {d['question']}", f"Contesto: {context.note}", f"Ricerca: {query}", ""]
    reasons = result.answer.text or "(nessuna frase supportata dagli studi trovati)"
    if d["decision"]:
        lines += [d["decision"]["text"], "", "Motivi:"]
    else:
        lines.append("Consiglio:")
    signals = ctx.signals("it")
    lines.append(
        "- Segnali dell'atleta: " + ("; ".join(signals) if signals else "nessuno rilevante")
    )
    lines.append(f"- Dagli studi: {reasons}")
    if d["decision"] and not d["decision"]["reasons_supported"]:
        lines.append(
            "- Attenzione: nessuna frase citata è confermata dagli abstract; la decisione "
            "si basa solo sui segnali dell'atleta."
        )
    lines.append("")
    dropped = [s for s in d["sentences"] if s["supported"] is False]
    if dropped:
        lines.append(f"Frasi scartate perché non supportate dall'abstract citato: {len(dropped)}")
    lines.append("Fonti:")
    cited = set(d["citations"])
    for s in d["sources"]:
        mark = "*" if s["pmid"] in cited else " "
        lines.append(
            f" {mark} PMID {s['pmid']} ({s['year']}, {s['study_type']}) {s['title'][:90]}"
            f"\n     {s['url']}"
        )
    lines.append("(* = citata nel consiglio)")
    return "\n".join(lines)
