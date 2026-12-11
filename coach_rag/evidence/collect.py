"""Build the public corpus and the systematic-review evaluation set.

Pipeline (``python -m coach_rag.evidence fetch``):

1. Topic queries (``corpus/queries.json``) -> PubMed esearch -> PMIDs.
2. Candidate systematic reviews -> keep those with a reference list in Europe PMC ->
   download the cited PMIDs (cached in ``data/pubmed/references.json``, resumable).
3. efetch everything; gold for a review = cited records that are primary studies with an
   abstract, published no later than the review.
4. Corpus = topic results + all cited records, **minus every evaluation review**.
5. Reviews are split into dev/test with a fixed seed; IDs go to ``eval/evidence/split.json``.

``--from-snapshot`` skips steps 1-2 and re-downloads exactly the PMIDs in the committed
snapshot files, so the numbers in the README can be reproduced even after PubMed changes.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from coach_rag.evidence import europepmc, pubmed
from coach_rag.evidence.corpus import SECONDARY, Article, save_articles
from coach_rag.evidence.http import Client, HttpError

Log = Callable[[str], None]

_OBJECTIVE_LABELS = ("OBJECTIVE", "OBJECTIVES", "PURPOSE", "AIM", "AIMS", "AIM(S)", "QUESTION")
# A sentence ends at ". " + capital letter (so "e.g." and "i.e." do not cut it) or at the end.
_END = r"(.+?)\.(?=\s+[A-Z(]|\s*$)"
_AIM_SENTENCE = re.compile(
    r"(?:the\s+)?(?:main\s+|primary\s+)?(?:aim|aims|purpose|objective|objectives|goal)\s+of\s+"
    r"(?:this|the\s+present|the\s+current|our)\b[^.]*?\s(?:was|were|is|are)\s+(to\s" + _END[1:],
    re.IGNORECASE,
)
_WE_AIMED = re.compile(
    r"\b(?:we|this\s+(?:systematic\s+)?review|this\s+meta-analysis|this\s+study)\s+"
    r"(?:aimed|aims|sought|seeks|set\s+out|intended)\s+(to\s" + _END[1:],
    re.IGNORECASE,
)
MIN_GOLD = 5


def extract_objective(article: Article) -> tuple[str, str]:
    """(question, source) for a review: its stated objective, else its title.

    ``source`` is ``objective_section``, ``objective_sentence`` or ``title``. Boilerplate
    such as "The aim of this systematic review was" is removed, leaving "to ...".
    """
    sections = re.split(r"\s(?=[A-Z][A-Z ()/]{2,40}:\s)", " " + article.abstract)
    for sec in sections:
        label, _, body = sec.strip().partition(": ")
        if label.strip() in _OBJECTIVE_LABELS and body.strip():
            text = body.strip()
            for pattern in (_AIM_SENTENCE, _WE_AIMED):
                match = pattern.search(text)
                if match:
                    return match.group(1).strip() + ".", "objective_section"
            return text, "objective_section"
    for pattern in (_AIM_SENTENCE, _WE_AIMED):
        match = pattern.search(article.abstract)
        if match:
            return match.group(1).strip() + ".", "objective_sentence"
    return article.title, "title"


def gold_studies(review: Article, cited: Iterable[Article]) -> list[str]:
    """Cited records that can be "included studies": primary, with abstract, not newer."""
    out = []
    for a in cited:
        if not a.abstract or not a.is_study or a.study_type in SECONDARY:
            continue
        if review.year is not None and a.year is not None and a.year > review.year:
            continue
        out.append(a.pmid)
    return sorted(set(out), key=int)


def split_ids(ids: Iterable[str], seed: int, dev_fraction: float) -> dict[str, list[str]]:
    """Deterministic dev/test split of review PMIDs."""
    ordered = sorted(set(ids), key=int)
    random.Random(seed).shuffle(ordered)
    n_dev = round(len(ordered) * dev_fraction)
    return {"dev": sorted(ordered[:n_dev], key=int), "test": sorted(ordered[n_dev:], key=int)}


@dataclass
class EvalQuestion:
    """One evaluation query built from a systematic review."""

    review_pmid: str
    question: str
    question_source: str
    review_year: int | None
    review_title: str
    gold: list[str]
    split: str

    def to_json(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class Paths:
    """Where downloaded and derived files live (``data/`` is git-ignored)."""

    data_dir: Path
    queries: Path
    split: Path
    snapshot: Path

    @property
    def corpus(self) -> Path:
        return self.data_dir / "corpus.jsonl"

    @property
    def evalset(self) -> Path:
        return self.data_dir / "evalset.jsonl"

    @property
    def references(self) -> Path:
        return self.data_dir / "references.json"


@dataclass
class Collector:
    """Runs the download pipeline with injectable clients (tests use fakes)."""

    paths: Paths
    ncbi: Client
    epmc: Client
    log: Log = print
    seed: int = 13
    dev_fraction: float = 0.4
    max_reviews: int = 260
    topic_limit: int | None = None  # cap per topic query (quick runs)
    cached_only: bool = False  # use only reviews whose references are already cached
    min_topic_overlap: float = 0.1  # share of gold studies also found by the topic queries
    references_path: Path | None = None  # share the reference cache across runs
    references_cache: dict[str, list[str]] = field(default_factory=dict)

    def config(self) -> dict[str, Any]:
        cfg: dict[str, Any] = json.loads(self.paths.queries.read_text())
        return cfg

    # -- step 1 -------------------------------------------------------------------------
    def topic_pmids(self) -> dict[str, list[str]]:
        cfg = self.config()
        out: dict[str, list[str]] = {}
        for q in cfg["queries"]:
            term = f"({q['term']}) AND {cfg['common_filter']}"
            out[q["id"]] = pubmed.esearch(
                self.ncbi,
                term,
                min(q["retmax"], self.topic_limit or q["retmax"]),
                mindate=cfg["mindate"],
                maxdate=cfg["maxdate"],
            )
            self.log(f"query {q['id']}: {len(out[q['id']])} PMIDs")
        return out

    # -- step 2 -------------------------------------------------------------------------
    def candidate_reviews(self) -> list[str]:
        cfg = self.config()
        rv = cfg["reviews"]
        term = f"({rv['term']}) AND {cfg['common_filter']}"
        ids = pubmed.esearch(
            self.ncbi, term, rv["retmax"], mindate=rv["mindate"], maxdate=rv["maxdate"]
        )
        try:
            with_refs = europepmc.with_reference_list(self.epmc, ids)
        except HttpError as exc:  # Europe PMC down: continue with the reviews already cached
            self._load_ref_cache()
            with_refs = set(self.references_cache)
            self.log(f"Europe PMC search failed ({exc}); using {len(with_refs)} cached reviews")
        kept = [p for p in ids if p in with_refs][: self.max_reviews]
        self.log(
            f"reviews: {len(ids)} candidates, {len(with_refs)} with reference list, "
            f"using {len(kept)}"
        )
        return kept

    @property
    def _ref_path(self) -> Path:
        return self.references_path or self.paths.references

    def _load_ref_cache(self) -> None:
        if self._ref_path.exists():
            self.references_cache = json.loads(self._ref_path.read_text())

    def fetch_references(self, review_pmids: list[str]) -> dict[str, list[str]]:
        self._load_ref_cache()
        todo = [p for p in review_pmids if p not in self.references_cache]
        self.log(f"references: {len(review_pmids) - len(todo)} cached, {len(todo)} to download")
        failed: list[str] = []
        for i, pmid in enumerate(todo, 1):
            try:
                self.references_cache[pmid] = europepmc.references(self.epmc, pmid)
            except HttpError as exc:  # one flaky review must not stop a 1-hour download
                failed.append(pmid)
                self.log(f"  skipping review {pmid}: {exc}")
            if i % 10 == 0 or i == len(todo):
                self._save_ref_cache()
                self.log(f"  references {i}/{len(todo)}")
        if failed:
            self.log(f"references: {len(failed)} reviews skipped (re-run to retry them)")
        return {p: self.references_cache[p] for p in review_pmids if p in self.references_cache}

    def _save_ref_cache(self) -> None:
        self._ref_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._ref_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.references_cache, indent=0))
        tmp.replace(self._ref_path)

    # -- steps 3-5 ----------------------------------------------------------------------
    def build(self, from_snapshot: bool = False) -> tuple[list[Article], list[EvalQuestion]]:
        """Download everything and write corpus, eval set, split and snapshot files."""
        if from_snapshot:
            snap = json.loads(self.paths.snapshot.read_text())
            split = json.loads(self.paths.split.read_text())
            topic = {"snapshot": snap["corpus_pmids"]}
            refs = {r["review_pmid"]: r["gold"] for r in split["reviews"]}
            seed, dev_fraction = split["seed"], split["dev_fraction"]
        else:
            topic = self.topic_pmids()
            if self.cached_only:
                self._load_ref_cache()
                cached = sorted(self.references_cache, key=int)[: self.max_reviews]
                self.log(f"quick run: {len(cached)} reviews with cached references")
                refs = {p: self.references_cache[p] for p in cached}
            else:
                refs = self.fetch_references(self.candidate_reviews())
            seed, dev_fraction = self.seed, self.dev_fraction
        review_ids = set(refs)
        wanted = {p for ids in topic.values() for p in ids} | {p for r in refs.values() for p in r}
        self.log(f"efetch: {len(review_ids)} reviews + {len(wanted)} corpus records")
        reviews = {a.pmid: a for a in pubmed.efetch(self.ncbi, sorted(review_ids, key=int))}
        records = {a.pmid: a for a in pubmed.efetch(self.ncbi, sorted(wanted, key=int))}
        for qid, ids in topic.items():
            for p in ids:
                if p in records:
                    records[p].sources.append(qid)
        for rid, ids in refs.items():
            for p in ids:
                if p in records:
                    records[p].sources.append(f"ref:{rid}")

        questions = self._questions(
            reviews, refs, records, 0.0 if from_snapshot else self.min_topic_overlap
        )
        split = split_ids([q.review_pmid for q in questions], seed, dev_fraction)
        which = {p: s for s, ids in split.items() for p in ids}
        for q in questions:
            q.split = which[q.review_pmid]
        # Evaluation reviews must never be retrievable: drop them (and any record without
        # an abstract) from the corpus.
        corpus = [a for p, a in records.items() if p not in review_ids and a.abstract and a.title]
        self._write(corpus, questions, seed, dev_fraction)
        return corpus, questions

    def _questions(
        self,
        reviews: dict[str, Article],
        refs: dict[str, list[str]],
        records: dict[str, Article],
        min_overlap: float,
    ) -> list[EvalQuestion]:
        out = []
        off_topic = 0
        for rid in sorted(refs, key=int):
            review = reviews.get(rid)
            if review is None:
                continue
            cited = [records[p] for p in refs[rid] if p in records]
            gold = gold_studies(review, cited)
            if len(gold) < MIN_GOLD:
                continue
            # On-topic check that does not involve any retriever: enough of the review's gold
            # studies must also be returned by the corpus topic queries.
            topical = sum(any(not s.startswith("ref:") for s in records[p].sources) for p in gold)
            if topical < min_overlap * len(gold):
                off_topic += 1
                continue
            question, source = extract_objective(review)
            out.append(
                EvalQuestion(rid, question, source, review.year, review.title, gold, split="")
            )
        self.log(
            f"eval set: {len(out)} reviews with >= {MIN_GOLD} gold studies "
            f"({off_topic} dropped as off-topic)"
        )
        return out

    def _write(
        self, corpus: list[Article], questions: list[EvalQuestion], seed: int, dev_fraction: float
    ) -> None:
        n = save_articles(corpus, self.paths.corpus)
        with self.paths.evalset.open("w", encoding="utf-8") as fh:
            for q in questions:
                fh.write(json.dumps(q.to_json(), ensure_ascii=False) + "\n")
        split_doc = {
            "about": "IDs only (no text). Gold = cited PubMed records that are primary studies "
            "with an abstract, not newer than the review (Europe PMC reference lists).",
            "seed": seed,
            "dev_fraction": dev_fraction,
            "counts": {s: sum(q.split == s for q in questions) for s in ("dev", "test")},
            "reviews": [
                {"review_pmid": q.review_pmid, "split": q.split, "gold": q.gold} for q in questions
            ],
        }
        self.paths.split.parent.mkdir(parents=True, exist_ok=True)
        self.paths.split.write_text(json.dumps(split_doc, indent=1) + "\n")
        self.paths.snapshot.parent.mkdir(parents=True, exist_ok=True)
        self.paths.snapshot.write_text(
            json.dumps({"corpus_pmids": sorted((a.pmid for a in corpus), key=int)}) + "\n"
        )
        self.log(f"wrote {n} articles to {self.paths.corpus}, {len(questions)} questions")


def load_evalset(path: str | Path, split: str | None = None) -> list[EvalQuestion]:
    """Read ``evalset.jsonl``; ``split`` keeps only ``dev`` or ``test``."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: run `python -m coach_rag.evidence fetch`")
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line]
    qs = [EvalQuestion(**r) for r in rows]
    return [q for q in qs if split is None or q.split == split]


def default_paths(root: Path, quick: bool = False) -> Paths:
    if quick:  # everything of a quick run stays in its own git-ignored folder
        d = root / "data" / "pubmed-quick"
        return Paths(d, root / "corpus" / "queries.json", d / "split.json", d / "snapshot.json")
    return Paths(
        data_dir=root / "data" / "pubmed",
        queries=root / "corpus" / "queries.json",
        split=root / "eval" / "evidence" / "split.json",
        snapshot=root / "corpus" / "snapshot_pmids.json",
    )


def make_collector(root: Path, log: Log = print, quick: bool = False, **kwargs: Any) -> Collector:
    if quick:  # reuse the full run's reference cache (read-only in cached_only mode)
        kwargs.setdefault("references_path", default_paths(root).references)
    return Collector(
        default_paths(root, quick), pubmed.make_client(), europepmc.make_client(), log, **kwargs
    )
