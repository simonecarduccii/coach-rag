# coach-rag

[![CI](https://github.com/simonecarduccii/coach-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/simonecarduccii/coach-rag/actions/workflows/ci.yml)

Retrieval-augmented running coach: local embeddings, hybrid retrieval, re-ranking and
cited answers over a training log, with a reproducible retrieval evaluation.
Runs entirely on your machine (Ollama), ships with a synthetic dataset only.

## Run it in one command

```bash
pip install -r requirements-dev.txt && make bench     # or: python -m bench
```

This evaluates every retrieval configuration on the 34 labelled questions with fixed
seeds and writes `bench/results.json` and `docs/benchmark.png`. The hash-embedder rows
always run; the nomic-embed-text rows run only if a local Ollama has the model, otherwise
they are skipped and the reason is recorded in the JSON. `make check` runs ruff, mypy
(strict) and the tests with coverage, the same steps as CI.

## Results: before and after this round of work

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

## Problem

An athlete's history lives in hundreds of small, structured records: workouts, daily
wellness (sleep, HRV, weight, ramp rate, VO2max), shoes, goals and coach notes. Questions
like *"am I ready for a tempo run tomorrow?"*, *"how did my long runs trend this month?"*
or *"which shoes have the most km?"* need the **right handful of records**, not the whole
log, and the answer must be **traceable** to them. That is a retrieval problem first and
a generation problem second, so this project measures retrieval explicitly.

## Architecture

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
    H --> I[Generator<br/>qwen2.5-coder:7b / extractive]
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

## Data: synthetic on purpose

`data/generate.py` (fixed seed 42) writes 17 weeks (2026-08-03 to 2026-11-30) of a
marathon build in Intervals.icu shape: 88 runs (intervals, tempo, easy, recovery, trail,
long), 120 wellness days (sleep, HRV, resting HR, weight, VO2max, CTL/ATL, ramp rate),
4 shoes, 3 goals and 12 coach notes, including an injury scare and a sick week.

Why synthetic: training and health data are personal. The repo must be safe to publish and
the evaluation must be reproducible by anyone, so **no real data is ever committed**.
To use real data locally, export it into the same file layout and point `--data` at it;
`data/real/` is git-ignored for exactly that.

## How to run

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
Models: `ollama pull nomic-embed-text` and `ollama pull qwen2.5-coder:7b`
(the LLM can be changed with `COACH_RAG_LLM`).

## Evaluation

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

## Limitations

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

## Privacy

- Everything runs locally: embeddings and generation go to a local Ollama server, no API
  keys, no paid services, no telemetry.
- The repository contains only generated data. `data/real/`, `index/` (embeddings of your
  data), `runs/`, `.env` and `*.npy` are git-ignored.
- Embedding caches are derived from your data: delete `index/` to remove them.

## License

MIT, see [LICENSE](LICENSE).
