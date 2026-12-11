PYTHON ?= python

.PHONY: install test lint typecheck check bench eval corpus corpus-snapshot evidence-index evidence-eval evidence-quick evidence-coach-eval

install:
	$(PYTHON) -m pip install -r requirements-dev.txt

test:
	$(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

typecheck:
	$(PYTHON) -m mypy

check: lint typecheck test

bench:
	$(PYTHON) -m bench

eval:
	$(PYTHON) eval/run_eval.py

# --- evidence engine (PubMed corpus; needs network for corpus, Ollama for nomic/qwen3) ---
corpus:            ## fresh download from PubMed + Europe PMC (~1 h: Europe PMC crawl delay)
	$(PYTHON) -m coach_rag.evidence fetch

corpus-snapshot:   ## re-download exactly the committed PMID lists (reproduces the README)
	$(PYTHON) -m coach_rag.evidence fetch --from-snapshot

evidence-index:
	$(PYTHON) -m coach_rag.evidence index --embedder ollama

evidence-eval:     ## test-split metrics vs BM25-only and vector-only, + faithfulness on 30 answers
	$(PYTHON) -m coach_rag.evidence eval --embedder ollama --faithfulness 30

evidence-quick:    ## end-to-end on the reviews already cached (no Europe PMC wait), 20 answers judged
	$(PYTHON) -m coach_rag.evidence fetch --quick
	$(PYTHON) -m coach_rag.evidence eval --embedder ollama --corpus data/pubmed-quick/corpus.jsonl \
		--evalset data/pubmed-quick/evalset.jsonl --index-dir index/evidence \
		--tuned data/pubmed-quick/tuned.json --out data/pubmed-quick/results.json --faithfulness 20

evidence-coach-eval: ## decision form vs plain answers on held-out coaching questions (invented contexts)
	$(PYTHON) -m coach_rag.evidence eval-coach --embedder ollama
