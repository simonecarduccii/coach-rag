# coach-rag

Retrieval-augmented running coach: local embeddings, hybrid retrieval, re-ranking and
cited answers over a training log, with a reproducible retrieval evaluation.
Runs entirely on your machine (Ollama), ships with a synthetic dataset only.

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
| `coach_rag/query.py` | Rule-based query understanding: "this month", "last week", "in October", "tomorrow", ISO dates, workout types, intents |
| `coach_rag/bm25.py` | Okapi BM25 (no external dependency) |
| `coach_rag/embeddings.py` | `OllamaEmbedder` (nomic-embed-text with `search_document:`/`search_query:` prefixes) and deterministic `HashEmbedder` for tests |
| `coach_rag/vector_store.py` | numpy matrix + cosine search, cached in `index/` keyed by a fingerprint of embedder and texts |
| `coach_rag/retrieval.py` | BM25, vector, and hybrid search (Reciprocal Rank Fusion) with pre-filtering |
| `coach_rag/rerank.py` | `LLMReranker` (pointwise 0-10 relevance score from a local LLM) and `HeuristicReranker` (intent/kind match, recency, term overlap) |
| `coach_rag/answer.py` | `LLMGenerator` (grounded prompt, hallucinated citation ids are stripped) and `ExtractiveGenerator` (offline) |
| `coach_rag/pipeline.py` | `CoachRAG`: parse, filter, retrieve, re-rank, generate |
| `eval/` | Questions with relevance labels, metrics runner |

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
pip install -r requirements.txt        # numpy, pytest (Ollama is optional)

python data/generate.py                # regenerate the synthetic dataset (already committed)
python -m pytest -q                    # 32 offline tests

python -m coach_rag demo               # 3 sample questions on the synthetic data
python -m coach_rag ask "How did my long runs trend this month?" --data data/synthetic
python -m coach_rag ask "Am I ready for a tempo run tomorrow?" --data data/real/ --today 2026-12-10

python eval/make_questions.py          # rebuild eval labels from the dataset
python eval/run_eval.py                # metrics table (hash + Ollama if reachable)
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
shoe mileage), never from a retriever's output. Metrics: Recall@5, MRR, nDCG@10 (binary
relevance) and per-query retrieval latency (re-ranking included, generation excluded).

Results on an Apple-silicon Mac, Python 3.15, 227 documents, 34 questions
(`python eval/run_eval.py [--llm-rerank]`):

| Embedder | Configuration | Recall@5 | MRR | nDCG@10 | Latency mean (ms) | p95 (ms) |
|---|---|---|---|---|---|---|
| hash (offline) | BM25 | 0.849 | 0.831 | 0.844 | 0.2 | 0.4 |
| hash (offline) | Vector | 0.836 | 0.901 | 0.885 | 0.1 | 0.2 |
| hash (offline) | Hybrid (RRF) | 0.855 | 0.895 | 0.892 | 0.2 | 0.3 |
| hash (offline) | Hybrid, no metadata filters | 0.526 | 0.527 | 0.530 | 0.2 | 0.3 |
| hash (offline) | Hybrid + heuristic re-rank | 0.882 | 0.931 | 0.912 | 0.6 | 0.9 |
| nomic-embed-text | BM25 | 0.849 | 0.831 | 0.844 | 0.4 | 0.9 |
| nomic-embed-text | Vector | 0.842 | 0.898 | 0.900 | 22.7 | 32.4 |
| nomic-embed-text | Hybrid (RRF) | 0.870 | 0.903 | 0.901 | 23.7 | 31.1 |
| nomic-embed-text | Hybrid, no metadata filters | 0.536 | 0.552 | 0.554 | 23.7 | 32.4 |
| nomic-embed-text | Hybrid + heuristic re-rank | 0.897 | 0.941 | 0.930 | 24.8 | 32.9 |
| nomic-embed-text | Hybrid + LLM re-rank (qwen2.5-coder:7b, top 15) | 0.891 | 0.926 | 0.928 | 5890 | 10639 |

Index build: 0.04 s (hash) vs ~4 s (nomic-embed-text) for 227 documents; cached in `index/` afterwards.

What the numbers say:

- **Metadata filters matter more than the ranking model**: removing them drops Recall@5
  from ~0.86 to ~0.53. Most coaching questions are scoped by time ("this month", "last
  week") and by workout type; pure similarity cannot know what "this month" means.
- **Hybrid beats either retriever alone**, and nomic-embed-text beats the hash baseline on
  hybrid recall, but the gap is small: the records are short, templated sentences where
  lexical overlap already carries most of the signal.
- **Re-ranking adds the last few points**, mainly by pushing the right *kind* of record
  (wellness for sleep/HRV questions, shoes for gear questions) and recent days for
  readiness questions.
- **The LLM re-ranker is not worth it here**: qwen2.5-coder:7b as a pointwise cross-encoder
  improves on plain hybrid (Recall@5 0.870 to 0.891) but lands slightly below the
  hand-written heuristic, at ~250x the latency (~6 s per query, 15 sequential calls).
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
- The heuristic re-ranker's weights are hand-set, not learned.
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
