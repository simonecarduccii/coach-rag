PYTHON ?= python

.PHONY: install test lint typecheck check bench eval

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
