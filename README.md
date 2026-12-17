# coach-rag

[![CI](https://github.com/simonecarduccii/coach-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/simonecarduccii/coach-rag/actions/workflows/ci.yml)

The scientific engine behind a running coach: hybrid retrieval over **public PubMed
abstracts** on endurance training, running, recovery, HRV, training load, tapering and
injuries, re-ranking with a local LLM, and answers whose every cited sentence is
**checked against the abstract it cites**. Everything runs locally (Ollama), no paid APIs.
The repository contains only the engine, the corpus *definition* and evaluation IDs; the
abstracts, indexes and embeddings are downloaded/built by scripts and git-ignored.

> Part 2 of this README documents the earlier training-log RAG (synthetic data), still in
> the package as `coach_rag.pipeline`.

## Quick start

```bash
pip install -r requirements-dev.txt
ollama pull nomic-embed-text && ollama pull qwen3:8b       # local models, free

make evidence-quick     # end to end on the reviews already cached (fetch, index, eval vs baselines)
make corpus             # full corpus + eval set (~1 h: Europe PMC asks for 10 s between calls)
make evidence-eval      # test-split metrics vs BM25-only and vectors-only, + faithfulness (~8 h on a shared 16 GB Mac)
make evidence-coach-eval  # decision form on held-out coaching questions (~1.5 h)
python -m coach_rag.evidence ask "How long should a marathon taper be?" \
    --athlete examples/athlete_context.json --study-type meta_analysis --study-type rct
```

## Data sources (public only)

| Source | What | Terms |
|---|---|---|
| [NCBI PubMed E-utilities](https://www.ncbi.nlm.nih.gov/books/NBK25497/) (`esearch`, `efetch`) | PMID, title, abstract, year, journal, publication types, MeSH headings | NLM [usage guidelines](https://www.ncbi.nlm.nih.gov/books/NBK25497/#chapter2.Usage_Guidelines_and_Requiremen): ≤ 3 requests/s without API key (we wait 0.4 s; 0.12 s with `NCBI_API_KEY`), `tool=coach-rag`, `email` only if you set `NCBI_EMAIL`. Abstracts remain the publishers' copyright, so they are never committed. |
| [Europe PMC REST API](https://europepmc.org/RestfulWebService) (`search`, `MED/{pmid}/references`) | Reference lists of systematic reviews (evaluation gold) | `www.ebi.ac.uk/robots.txt` sets `Crawl-Delay: 10` for `*`: we wait 10 s between every call. |

Note on robots.txt: `eutils.ncbi.nlm.nih.gov/robots.txt` disallows crawlers; E-utilities
is NCBI's documented programmatic API, which we use as its usage guidelines prescribe
(rate limit, `tool`, batched POSTs), never crawling web pages.

The corpus is defined by the queries in [`corpus/queries.json`](corpus/queries.json)
(11 topics, PubMed syntax with MeSH and title/abstract fields, `hasabstract`, English,
1990-2026). After a download, the exact PMID lists are written to
`corpus/snapshot_pmids.json` and `eval/evidence/split.json` (IDs only, no text), so
`make corpus-snapshot` re-downloads exactly the same records later.

## How it works

```mermaid
flowchart LR
    Q[Question + filters<br/>year, study type] --> B[BM25<br/>inverted index]
    Q --> V[nomic-embed-text<br/>cosine, cached .npy]
    B --> F[Reciprocal Rank Fusion]
    V --> F
    F --> R[Re-rank top N<br/>qwen3:8b yes/no log-odds]
    R --> G[Quote abstract sentences, rephrase<br/>with PMID citations, qwen3:8b]
    A[Athlete context dict<br/>adapter, optional keys] --> G
    G --> C[Support check per cited sentence<br/>qwen3:8b entailment / lexical]
    C --> O[JSON: sentences + verdicts + sources]
```

| Module (`coach_rag/evidence/`) | Responsibility |
|---|---|
| `pubmed.py`, `europepmc.py`, `http.py` | Rate-limited clients with retries (stdlib only) |
| `corpus.py` | `Article` (PMID, title, abstract, year, journal, publication types, MeSH), study-type mapping, JSONL |
| `collect.py` | Download pipeline, eval-set construction (objective extraction, gold filtering, seeded split) |
| `search.py` | `EvidenceIndex`: BM25 + vectors, RRF, filters on year range / study type / excluded PMIDs |
| `rerank.py` | `LLMReranker`: pointwise yes/no relevance from token log-probabilities, parallel, cached |
| `answer.py` | Generators (grounded extract-then-rephrase / free LLM / extractive), decision form, citation parsing, `verify()` with `LLMSupportJudge` or `LexicalSupportJudge`, translation of verified sentences |
| `athlete.py` | Adapter for the coach's athlete dict (all keys optional), signals in English and Italian |
| `coach.py` | Daily command: local Running Coach context, query rewrite, Italian report |
| `engine.py` | `EvidenceEngine` and `ask()`: the interface for Running Coach |
| `evaluate.py`, `cli.py` | Metrics, dev tuning, paired bootstrap, faithfulness; `python -m coach_rag.evidence` |

Study types come from PubMed publication types: `meta_analysis`, `systematic_review`,
`guideline`, `rct`, `clinical_trial`, `observational`, `case_report`, `review`, `other`.

**Re-ranking.** For each of the top-N hybrid candidates, qwen3:8b (thinking off) is asked
whether the study directly investigates the question; the score is
`log P(yes) - log P(no)` of the first token (Ollama `logprobs`), plus
`-w·log(first-stage rank)`. N and w are chosen on the dev split.

**Citation check.** The answer must end each finding with `[PMID:…]`. Ids not in the
retrieved context are removed; each cited sentence is then judged against the abstracts
it cites (LLM entailment as yes/no log-odds > 0; an offline lexical judge requires the
claim's content words and every number to appear in the abstract). Unsupported sentences
are flagged (`supported: false`) or dropped with `drop_unsupported=True`.

## Interface for Running Coach

```python
from coach_rag.evidence.engine import EvidenceEngine

engine = EvidenceEngine.load()  # data/pubmed/corpus.jsonl + index/evidence/ (cached)
result = engine.ask(
    "Should I reduce volume this week?",
    athlete={
        "fitness": {"CTL": 58, "ATL": 81, "TSB": -23},  # any dict, keys optional
        "recovery": {"level": "leggero", "reasons": ["HRV sotto baseline"]},
    },
    min_year=2005,
    study_types=["meta_analysis", "systematic_review", "rct"],
    use_hints=True,  # add search topics derived from the context
)
payload = result.to_dict()
# {"answer", "sentences": [{"text", "pmids", "supported", "score"}], "faithfulness",
#  "citations", "sources": [{"pmid", "title", "year", "study_type", "url", ...}], ...}
```

CLI equivalent: `python -m coach_rag.evidence ask "..." --athlete ctx.json --json`.

### Daily use: `coach`

```bash
python -m coach_rag.evidence coach --question "Con il mio HRV sotto la baseline, faccio il lungo di domenica?"
```

Step-by-step guide in Italian with a worked example: [`docs/PROVA.md`](docs/PROVA.md).

- **Context**: `GET http://127.0.0.1:<port>/api/data` from the local Running Coach server
  (`--port`, default 8765). Only loopback hosts are accepted and the response stays in
  memory. If the server does not answer, the invented
  `examples/athlete_context.json` is used and the output says so (`--example` forces it).
- **Search query**: the (Italian) question is rewritten by qwen3:8b into a short English
  PubMed-style query; the corpus is English.
- **Decision first**: the answer opens with `Decisione: Sì | No | Sì, ma ridotto: <what
  and how much>`, then the reasons: the athlete's signals (in Italian) and the cited
  findings. The decision line carries no citation; the findings after it are verified one
  by one and unsupported ones are dropped. If none survives, the output says that the
  decision rests on the athlete's signals only.
- **Extract, then rephrase** (`GroundedGenerator`): from each retrieved study, 1-2
  results/conclusion sentences are quoted with ids `E1…En`; the LLM may only restate those
  and cites the ids, which are mapped back to PMIDs. A cited sentence can therefore only
  point at the abstract it was built from.
- **Verify in English, then translate**: the judge compares English with English
  (cross-lingual judging was unreliable); only the sentences that survived are translated,
  with their `[PMID:…]` kept (a translation that loses a citation is discarded).
- `--json` returns the same contract as `ask()` plus `decision {label, text, text_en,
  reasons_supported}`, `context_source` and `search_query`.

The athlete context is a dict whose fields change over time, so the engine does not bind
to them (`athlete.py`): keys are matched case-insensitively with Italian/English aliases,
unknown keys are rendered generically into the prompt, wrong types are ignored. Fields
it currently understands: `fitness` (CTL/ATL/TSB), `health` (HRV, resting HR, sleep with
28-day baseline and 7-day minimum), `ramp_rate {value, date}`, `vo2max {value, date}`,
`recovery {level: ok|leggero|recupero, reasons}`, `upcoming`, `weekly`/`load`,
`marathons`/`goal` (race, date, target). From these it derives signals (TSB ≤ -20,
ramp rate ≥ 6, HRV < 90% of baseline, recovery not ok, race within 28 days) used in the
prompt and, if `use_hints`, as extra search topics. The context is never stored or logged.
[`examples/athlete_context.json`](examples/athlete_context.json) contains invented values only.

## Evaluation on held-out systematic reviews

- **Questions**: on-topic systematic reviews / meta-analyses on the same topics (PubMed
  `"systematic review"[pt] OR "meta-analysis"[pt]`, 2010-2025) whose reference list is in
  Europe PMC. Query = the review's stated objective (OBJECTIVE/PURPOSE/AIM section, else
  the "the aim of this review was to…" sentence, else the title).
- **Gold**: the PubMed records the review cites that are primary studies (not reviews,
  meta-analyses, guidelines, letters, comments), have an abstract and are not newer than
  the review; reviews with fewer than 5 such studies are dropped. This is the standard
  "citations as included studies" proxy: reference lists also contain background papers,
  so absolute numbers are a lower bound.
- **Leakage control**: every evaluation review is removed from the corpus; every query is
  filtered to `year <= review year`, identically for all systems.
- **Split**: review PMIDs shuffled with seed 13, 40% dev / 60% test
  (`eval/evidence/split.json`). RRF constant, re-rank depth and weight are tuned on dev
  only (`eval/evidence/tuned.json`); the numbers below are **test only**.
- **Baselines**: BM25 only and nomic-embed-text vectors only. Paired bootstrap (2000
  resamples) gives 95% CIs of the differences.
- **Metrics**: Recall@10, MRR, nDCG@10 (binary), Recall@100 (candidate depth); citation
  faithfulness = supported cited sentences / cited sentences (qwen3:8b judge; lexical
  judge as a second, independent signal), citation coverage and invalid-PMID rate.

### Results (test split, full run)

Full run (`make corpus && make evidence-eval`, 2026-12-14/15): 17,456 abstracts, 260
candidate reviews of which **126 on-topic** with ≥ 5 gold studies (50 dev / 76 test, split
seed 13), qwen3:8b + nomic-embed-text on an Apple-silicon Mac (16 GB). Everything below is
the **test** split; RRF k = 30, re-rank depth 30 and mix weight 0 were chosen on dev only.
IDs, tuned settings and all numbers: [`eval/evidence/`](eval/evidence/)
(`results.json`, `tuned.json`, `split.json`, `corpus/snapshot_pmids.json`). The earlier
25-review quick sample gave the same ranking of systems ([`quick/`](eval/evidence/quick/)).

| System (test, n = 76 reviews) | Recall@10 | MRR | nDCG@10 | Recall@100 |
|---|---|---|---|---|
| BM25 only (baseline) | 0.073 | 0.450 | 0.253 | 0.279 |
| Vectors only, nomic-embed-text (baseline) | 0.081 | 0.512 | 0.314 | 0.333 |
| Hybrid BM25 + vectors (RRF, k = 30) | 0.085 | 0.509 | 0.314 | 0.330 |
| **Hybrid + qwen3:8b re-rank (top 30)** | **0.119** | **0.724** | **0.466** | 0.330 |

Paired bootstrap (2000 resamples), nDCG@10 difference [95% CI]: re-rank vs BM25
**+0.214 [0.171, 0.260]**, re-rank vs vectors **+0.152 [0.113, 0.188]**; hybrid vs BM25
+0.062 [0.034, 0.091], hybrid vs vectors −0.001 [−0.027, 0.027] (no difference). MRR:
re-rank vs BM25 +0.274 [0.197, 0.353].

Recall@10 looks small because a test review cites 46 eligible studies on average (median
38): even a perfect top 10 would reach a Recall@10 of 0.29 on average. MRR and nDCG@10 are the informative metrics.

#### Citation faithfulness

Judge: qwen3:8b yes/no log-odds on "does the abstract support the claim?"; 30 test
questions, 6 sources per answer, same sources for the two re-ranked rows.

| Context → generator | Cited sentences | Supported (qwen3 judge) | Supported (lexical judge) | Sentences with a citation | Invalid PMIDs |
|---|---|---|---|---|---|
| BM25 only → free LLM (baseline) | 121 | 0.81 | 0.81 | 0.90 | 0 |
| Hybrid + re-rank → free LLM | 124 | 0.86 | 0.89 | 0.89 | 0 |
| **Hybrid + re-rank → extract-then-rephrase** | 135 | **0.96** | **0.97** | 0.93 | 0 |

Judge check (`judge_calibration`, 20 true claims = an abstract's own conclusion, 20 false =
another abstract's conclusion): qwen3 judge accepts 100% of true and rejects 95% of false
claims; the lexical judge 100% / 100%. These negatives are easy (unrelated abstracts): the
judge is not tested on subtly wrong claims such as a swapped number or direction, so read
the faithfulness figures as an upper bound.

**Correction of the earlier figures.** The first version of this README reported 0.32
(BM25) and 0.40 (re-rank) from a judge prompt that turned out to be miscalibrated: it
scored near-verbatim copies of abstract sentences as unsupported (log-odds −1 to −2.5).
With a plain "does the abstract support the claim?" prompt supported claims score about
+20 and unsupported ones about −30, and the calibration above passes. The old numbers were
mostly a judge artifact and should not be quoted; the new ones are the baseline for the
comparison. Differences between rows are not tested for significance (30 answers, 121-135
cited sentences each): the 0.96 vs 0.86 gap is large relative to that, 0.86 vs 0.81 is not. Re-running the
extract-then-rephrase row on the same sources gave 0.97 before a small fix to citation
placement and 0.96 after (2 sentences), which is the run-to-run noise to expect.

What the numbers say:

- **Re-ranking is where the retrieval gain is**: MRR rises from 0.45-0.51 to 0.72 and
  nDCG@10 from 0.25-0.31 to 0.47. Its cost is latency: 30 yes/no calls (3-7 s each on this
  Mac) made an uncached test query take 92 s on average (p95 151 s, first full run); the
  re-rank latency in `results.json` is the cached one (re-run on the same scores).
- **Hybrid ≈ vectors > BM25**: nomic-embed-text already beats BM25 on long
  objective-style queries; fusion helps over BM25 but not over vectors. The dev split
  chose RRF k = 30, depth 30, weight 0 (deeper was monotonically better up to 30).
- **Quoting abstract sentences is the faithfulness lever**: 0.96 vs 0.86 for the free
  LLM on the same sources, with no loss of coverage (93% of sentences cited). Re-ranked
  sources help less (0.81 → 0.86). Unsupported sentences are still flagged
  (`supported: false`) or dropped (`drop_unsupported`, the default for `coach`).

### Decision form on coaching questions

`make evidence-coach-eval` (2026-12-11, full corpus of 17,456 abstracts): 12 held-out
coaching questions in Italian ([`eval/evidence/coach_questions.json`](eval/evidence/coach_questions.json),
written once, never used for tuning), each asked with two **invented** athlete contexts
("affaticato": HRV below baseline, TSB −23; "fresco": HRV at baseline, TSB +6) = 24 answers
per system. Every system gets the same retrieval (one English query per question, hybrid +
re-rank, top 6); answers are judged in English by qwen3:8b, before translation, with
nothing dropped. Numbers: [`eval/evidence/coach_results.json`](eval/evidence/coach_results.json).

| System (24 answers) | Cited sentences | Faithfulness | Sentences with a citation | Answers with ≥ 1 supported reason |
|---|---|---|---|---|
| Free LLM, decision form (baseline) | 64 | 0.48 | 0.86 | 16 |
| **Extract-then-rephrase, decision form** | 55 | **0.96** | 0.98 | 23 |
| Extract-then-rephrase, plain answer | 59 | 0.90 | 0.98 | 24 |

- Quoting abstract sentences doubles faithfulness in the decision form (0.48 → 0.96). The
  free LLM does far worse here than on review questions (0.86 above): with an athlete
  context it mixes the athlete's situation into sentences it cites to a study. With
  `drop_unsupported` (the default for `coach`) the remaining unsupported sentences are
  removed before the user sees them.
- Asking for a decision does not cost faithfulness here (0.96 vs 0.90 for the plain
  answer, 55 vs 59 cited sentences; 24 answers, no CI, so read it as "no worse"). In 1 of
  24 answers no cited reason survives; the report then says that the decision rests on
  the athlete's signals only.
- Every answer had a parseable decision (yes / no / reduced). The first version of the
  prompt let "No" come without an alternative and answered No to 8 of 12 fresh-athlete
  questions; asking for "what to do instead, with amounts" after every label gave the
  numbers below. Decisions, tired / fresh: yes 1 / 4, reduced 3 / 7, no 8 / 1. These
  counts are descriptive, not a quality score: "No" is the right answer to "Devo
  prendere un giorno di riposo in più?" for a fresh athlete. Whether the decision itself
  is right is **not** measured: that needs a coach's labels.
- The model sometimes writes the evidence ids before its sentence (`[E2] ...`); they are
  moved to the end of that sentence before citations are checked. A first measurement
  without that fix gave 0.80 for this row, because some sentences carried a neighbour's
  citation; the table is the re-measurement with the final code.
- Some search rewrites drift ("ripetute" became "sprints"); retrieval quality of the
  rewritten queries is not measured separately.

## Limitations

- **Test set size**: 76 test reviews (126 on-topic out of 260 candidates). CIs above are
  from a paired bootstrap over reviews; the faithfulness rows use 30 answers and have no CI.
- **Gold is a proxy**: a review's reference list includes background studies and misses
  included studies Europe PMC could not match to a PMID. Only on-topic reviews are kept
  (≥ 10% of their gold also returned by the corpus topic queries, a rule that uses no
  retriever); 134 of 260 candidate reviews were dropped as off-topic (blood pressure,
  asthma...), so the questions are about running, recovery, load and related topics.
- **Corpus coverage**: Recall@100 ≈ 0.33 means many cited studies are in the corpus but far
  down the ranking, or phrased very differently from the objective; the corpus includes all
  cited records, so this is a retrieval limit, not a coverage one.
- **Same model judges and writes**: qwen3:8b both generates and judges faithfulness; a
  stronger or different judge would be more credible. The lexical judge is a second signal,
  and the judge was only checked on easy negatives (see above). The grounded generator's
  sentences are near-quotes of the abstract by construction, so a high score there partly
  reflects that; the decision line and the "For this athlete" sentence are never checked.
- **Latency**: LLM re-ranking and judging need a local Ollama and are slow on a 16 GB Mac,
  especially when other tools share the server (we pin `num_ctx` to avoid model reloads,
  and cache re-rank scores in `index/evidence/rerank_cache.json`). For daily use, lower the
  depth (`Settings.candidates`) or skip re-ranking (`reranker="none"`).
- **Athlete context** only shapes the prompt and (optionally) the search topics; it does
  not change filters, and the "For this athlete" sentence is advice, never cited or checked.

## Privacy

- No personal or health data in the repo: the corpus is public literature, the example
  athlete context is invented, the athlete dict passed at runtime is never persisted.
- `data/pubmed/`, `data/pubmed-quick/`, `index/` (embeddings, LLM score caches), `runs/`
  and `.env` are git-ignored; delete them to remove all derived data.
- All models run in a local Ollama; nothing leaves the machine except the public
  PubMed/Europe PMC queries.

## Engineering

`make check` = ruff (lint + format) + mypy strict + pytest with coverage ≥ 85% (CI on
Python 3.10 and 3.12, no network, no Ollama: every model-backed component has an offline
twin and all HTTP is faked in tests).

---

# Part 2: training-log RAG (v0.2, synthetic data)

### Run it in one command

```bash
pip install -r requirements-dev.txt && make bench     # or: python -m bench
```

This evaluates every retrieval configuration on the 34 labelled questions with fixed
seeds and writes `bench/results.json` and `docs/benchmark.png`. The hash-embedder rows
always run; the nomic-embed-text rows run only if a local Ollama has the model, otherwise
they are skipped and the reason is recorded in the JSON. `make check` runs ruff, mypy
(strict) and the tests with coverage, the same steps as CI.

### Results: before and after this round of work

Headline configuration (hybrid BM25 + vectors, metadata filters, heuristic re-rank),
34 questions, 227 documents. "Before" is commit `fae5ff9` (`bench/results_before.json`).
The questions and relevance labels are unchanged.

| Embedder | Metric | Before | After |
|---|---|---|---|
| hash (offline) | Recall@5 | 0.882 | **0.926** |
| hash (offline) | MRR | 0.931 | **1.000** |
| hash (offline) | nDCG@5 | 0.913 | **0.983** |
| nomic-embed-text | Recall@5 | 0.897 | **0.934** |
| nomic-embed-text | MRR | 0.941 | **1.000** |
| nomic-embed-text | nDCG@5 | 0.929 | **0.987** |

| Engineering | Before | After |
|---|---|---|
| Tests | 32 passed | 67 passed (1 Ollama integration test, skipped in CI) |
| Coverage (`coach_rag` + `bench`) | 91% | 99% (CI fails under 85%) |
| `ruff check` / `ruff format --check` | 22 errors / 20 files unformatted | clean / clean |
| `mypy --strict` | 4 errors | clean |
| CI | none | GitHub Actions: ruff, mypy, pytest + coverage, offline bench (Python 3.10 and 3.12) |

![Retrieval metrics before and after](docs/benchmark.png)

What changed, and why each change generalises beyond this question set:

- **Coach-note tags are searchable.** Notes already carried topic tags (`illness`,
  `shoes`...) as metadata, but only the body was indexed. The chunk now ends with
  `Topics: ...`, so a question about illness finds the "head cold" note.
- **A note tagged with a question's topic counts as a match for that topic** in the
  re-ranker (a `shoes` note for a shoe question), using the same keyword lists as intent
  detection: no new hand-made table.
- **Time-scoped questions demote undated records.** "Am I ready tomorrow?" used to
  surface the shoe catalogue (undated records pass date filters); shoes and goals are now
  demoted unless the question asks about them.
- **"End of / early October" is parsed** to the last / first 7 days of the month, and the
  re-ranker prefers days close to the anchor date (also used for ISO dates).
- **Superlatives use metadata.** "most km", "high mileage", "longest" rank the matching
  records by `distance_km` instead of trusting text similarity to understand "most".


```
$ python -m coach_rag ask "Which shoes have the most km?" --data data/synthetic
# 227 documents | embedder=ollama-nomic-embed-text | reranker=heuristic | generator=llm-qwen2.5-coder:7b

The shoes with the most km are:
1. "Cloudline Trainer" with 789 km [shoe:g1].
2. "Aero Daily 2" with 706 km [shoe:g4].
3. "Velox Racer" with 390 km [shoe:g2].
4. "Trailmark GTX" with 149 km [shoe:g3].

Sources:
  [shoe:g2] Running shoes "Velox Racer" (gear): total mileage 390 km on this shoe, active, ...
  [shoe:g1] Running shoes "Cloudline Trainer" (gear): total mileage 789 km on this shoe, active, ...
  ...
```

### Problem

An athlete's history lives in hundreds of small, structured records: workouts, daily
wellness (sleep, HRV, weight, ramp rate, VO2max), shoes, goals and coach notes. Questions
like *"am I ready for a tempo run tomorrow?"*, *"how did my long runs trend this month?"*
or *"which shoes have the most km?"* need the **right handful of records**, not the whole
log, and the answer must be **traceable** to them. That is a retrieval problem first and
a generation problem second, so this project measures retrieval explicitly.

### Architecture

```mermaid
flowchart LR
    A[Intervals.icu-shaped JSON<br/>data/synthetic or --data DIR] --> B[loader/intervals_json.py]
    B --> C[Chunking<br/>1 record = 1 document<br/>+ metadata]
    C --> D[BM25 index]
    C --> E[Embeddings<br/>nomic-embed-text / hash]
    E --> F[(index/*.npy<br/>local cache)]
    Q[Question] --> P[Query parser<br/>dates, workout type, intents]
    P -->|metadata filters| D
    P -->|metadata filters| F
    D --> G[Reciprocal Rank Fusion]
    F --> G
    G --> H[Re-ranker<br/>LLM cross-encoder / heuristic]
    H --> I[Generator<br/>qwen3:8b / extractive]
    I --> J[Answer + validated citations]
```

| Module | Responsibility |
|---|---|
| `coach_rag/loader/intervals_json.py` | Reads `activities/wellness/gear/goals/notes.json` from a folder |
| `coach_rag/documents.py` | Chunking: one workout / day / shoe / goal / note per document, with metadata (date, workout type, km, pace, HR...) |
| `coach_rag/query.py` | Rule-based query understanding: "this month", "last week", "in October", "end of October", "tomorrow", ISO dates, workout types, intents, superlatives |
| `coach_rag/bm25.py` | Okapi BM25 (no external dependency) |
| `coach_rag/embeddings.py` | `OllamaEmbedder` (nomic-embed-text with `search_document:`/`search_query:` prefixes) and deterministic `HashEmbedder` for tests |
| `coach_rag/vector_store.py` | numpy matrix + cosine search, cached in `index/` keyed by a fingerprint of embedder and texts |
| `coach_rag/retrieval.py` | BM25, vector, and hybrid search (Reciprocal Rank Fusion) with pre-filtering |
| `coach_rag/rerank.py` | `LLMReranker` (pointwise 0-10 relevance score from a local LLM) and `HeuristicReranker` (intent/kind/tag match, recency, anchor date, undated demotion, metadata superlatives, term overlap) |
| `coach_rag/answer.py` | `LLMGenerator` (grounded prompt, hallucinated citation ids are stripped) and `ExtractiveGenerator` (offline) |
| `coach_rag/pipeline.py` | `CoachRAG`: parse, filter, retrieve, re-rank, generate |
| `coach_rag/evaluation.py` | Question loading/validation, metrics per configuration, Markdown table |
| `bench/` | `python -m bench`: reproducible benchmark, `results.json` + chart |
| `eval/` | Questions with relevance labels, ad-hoc runner (incl. the slow LLM re-ranker) |

Design choices worth calling out:

- **One record = one chunk.** Training data is already atomic; splitting by tokens would
  mix days. Each chunk is a readable sentence (good for BM25 and embeddings) plus
  structured metadata (good for filters and for the generator).
- **Filters before ranking.** Relative dates are resolved against the last day in the
  dataset (or `--today`), and workout-type filters only apply when the question is about
  workouts (a shoe question that mentions "trail runs" must still reach the shoe record).
- **Citations are validated**: any `[doc-id]` the LLM writes that was not in its context
  is removed, and an answer with no valid citation is flagged.
- **Every model-backed component has an offline twin** (hash embedder, heuristic re-ranker,
  extractive generator), so tests and CI need no Ollama.

### Data: synthetic on purpose

`data/generate.py` (fixed seed 42) writes 17 weeks (2026-08-03 to 2026-11-30) of a
marathon build in Intervals.icu shape: 88 runs (intervals, tempo, easy, recovery, trail,
long), 120 wellness days (sleep, HRV, resting HR, weight, VO2max, CTL/ATL, ramp rate),
4 shoes, 3 goals and 12 coach notes, including an injury scare and a sick week.

Why synthetic: training and health data are personal. The repo must be safe to publish and
the evaluation must be reproducible by anyone, so **no real data is ever committed**.
To use real data locally, export it into the same file layout and point `--data` at it;
`data/real/` is git-ignored for exactly that.

### How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt    # numpy + pytest, ruff, mypy, matplotlib (Ollama is optional)

python data/generate.py                # regenerate the synthetic dataset (already committed)
make check                             # ruff + mypy --strict + 67 tests with coverage
make bench                             # bench/results.json + docs/benchmark.png

python -m coach_rag demo               # 3 sample questions on the synthetic data
python -m coach_rag ask "How did my long runs trend this month?" --data data/synthetic
python -m coach_rag ask "Am I ready for a tempo run tomorrow?" --data data/real/ --today 2026-12-10

python eval/make_questions.py          # rebuild eval labels from the dataset
python eval/run_eval.py                # same metrics table, timestamped JSON in runs/
python eval/run_eval.py --llm-rerank   # also score the LLM re-ranker (slower)
```

Every component defaults to `auto`: Ollama models are used when `http://localhost:11434`
answers (override with `OLLAMA_HOST`), otherwise the offline fallbacks. Force them with
`--embedder hash|ollama`, `--reranker llm|heuristic|none`, `--generator llm|extractive`.
Models: `ollama pull nomic-embed-text` and `ollama pull qwen3:8b` (default since v0.3, thinking off)
(the LLM can be changed with `COACH_RAG_LLM`).

### Evaluation

`eval/questions.jsonl` holds 34 questions across 8 categories (readiness, trends, counts,
wellness, lookups by date, shoes, goals, coach notes). Relevance labels are computed by
`eval/make_questions.py` from **structured metadata** (dates, workout types, note tags,
shoe mileage), never from a retriever's output. Metrics: Recall@5, MRR, nDCG@5 and
nDCG@10 (binary relevance) and per-query retrieval latency (re-ranking included,
generation excluded).

Results on an Apple-silicon Mac, Python 3.15, 227 documents, 34 questions
(`python -m bench`; the LLM re-rank row comes from `python eval/run_eval.py --llm-rerank`):

| Embedder | Configuration | Recall@5 | MRR | nDCG@5 | nDCG@10 | Latency mean (ms) | p95 (ms) |
|---|---|---|---|---|---|---|---|
| hash (offline) | BM25 | 0.879 | 0.838 | 0.854 | 0.879 | 0.2 | 0.4 |
| hash (offline) | Vector | 0.873 | 0.907 | 0.880 | 0.912 | 0.1 | 0.2 |
| hash (offline) | Hybrid (RRF) | 0.892 | 0.904 | 0.900 | 0.922 | 0.2 | 0.3 |
| hash (offline) | Hybrid, no metadata filters | 0.540 | 0.529 | 0.504 | 0.541 | 0.3 | 0.3 |
| hash (offline) | Hybrid + heuristic re-rank | 0.926 | 1.000 | 0.983 | 0.988 | 0.7 | 0.9 |
| nomic-embed-text | BM25 | 0.879 | 0.838 | 0.854 | 0.879 | 0.3 | 0.4 |
| nomic-embed-text | Vector | 0.849 | 0.904 | 0.887 | 0.908 | 24.6 | 28.5 |
| nomic-embed-text | Hybrid (RRF) | 0.884 | 0.913 | 0.902 | 0.923 | 24.9 | 27.9 |
| nomic-embed-text | Hybrid, no metadata filters | 0.536 | 0.537 | 0.505 | 0.551 | 25.0 | 27.6 |
| nomic-embed-text | Hybrid + heuristic re-rank | 0.934 | 1.000 | 0.987 | 0.993 | 26.5 | 31.8 |
| nomic-embed-text | Hybrid + LLM re-rank (qwen2.5-coder:7b, top 15), *measured at `fae5ff9`, not re-run* | 0.891 | 0.926 | n/a | 0.928 | 5890 | 10639 |

Index build: 0.04 s (hash) vs ~4 s (nomic-embed-text) for 227 documents; cached in `index/` afterwards.

What the numbers say:

- **Metadata filters matter more than the ranking model**: removing them drops Recall@5
  from ~0.89 to ~0.54. Most coaching questions are scoped by time ("this month", "last
  week") and by workout type; pure similarity cannot know what "this month" means.
- **Hybrid beats either retriever alone**, and nomic-embed-text beats the hash baseline on
  hybrid recall, but the gap is small: the records are short, templated sentences where
  lexical overlap already carries most of the signal.
- **Re-ranking adds the last few points**, mainly by pushing the right *kind* of record
  (wellness for sleep/HRV questions, shoes for gear questions) and recent days for
  readiness questions.
- **The LLM re-ranker is not worth it here**: in the `fae5ff9` measurement, qwen2.5-coder:7b
  as a pointwise cross-encoder improved on plain hybrid (Recall@5 0.870 to 0.891) but landed
  below the hand-written heuristic (0.897 then, 0.934 now), at ~250x the latency (~6 s per query, 15 sequential calls).
  A 7B code model is not a calibrated relevance judge; with this data, cheap
  domain-aware signals win.

### Limitations

- The evaluation set is small (34 questions) and synthetic; labels follow simple rules, and
  the same rule-based parser that labels workout types also drives the filters, so the
  filtered rows are optimistic. Treat the table as a regression harness, not a benchmark.
- Query parsing is rule-based English; it does not handle "two Sundays ago" or other languages.
- Aggregate questions ("total km in October") are answered from retrieved records only; a
  production coach should route those to SQL/pandas tools rather than to retrieval.
- The LLM re-ranker is pointwise and sequential (one call per candidate): accurate on
  intent but slow; batching or a dedicated cross-encoder would cut latency.
- The heuristic re-ranker's weights are hand-set, not learned, and the new signals were
  designed after reading this eval set's misses. Questions and labels were not touched, but
  there is no held-out split, so expect part of the gain to be optimistic on new questions.
  The two remaining misses are honest: a "shoes for tempo" coach note that never says
  "tempo", and an end-of-month window where similarity cannot tell Oct 27 from Oct 28.
- Citation *coverage* is not enforced: invalid ids are removed, but a 7B model sometimes
  cites only some of the sentences it grounds (the CLI always prints the sources it used).
  Generation quality is not part of the automatic eval.

### Privacy

- Everything runs locally: embeddings and generation go to a local Ollama server, no API
  keys, no paid services, no telemetry.
- The repository contains only generated data. `data/real/`, `index/` (embeddings of your
  data), `runs/`, `.env` and `*.npy` are git-ignored.
- Embedding caches are derived from your data: delete `index/` to remove them.

### License

MIT, see [LICENSE](LICENSE).
## Prova

Esempio offline dichiarato: `python -m coach_rag.evidence coach --example`.
Lo script `scripts/check_v1.sh` esegue i controlli documentali e i controlli CI.

## Numeri

Sull'evaluation test (76 review), nDCG@10 è 0.4663 per hybrid + re-rank e 0.253
per BM25 only (`eval/evidence/results.json`). La fedeltà delle frasi citate è 0.9636
su 55 frasi citate nella forma decisionale (`eval/evidence/coach_results.json`).

## Limiti

La correttezza delle decisioni NON è misurata: è riportata solo la fedeltà delle
frasi citate (0.96), oltre a nDCG@10 0.466 vs 0.253 BM25. La valutazione della
fedeltà è fatta dallo stesso modello locale e può sbagliare; gli abstract non sono
gli articoli completi. Non sostituisce un medico: con sintomi o malattia, il consiglio
corretto è fermarsi.
