#!/usr/bin/env bash
set -eu

status=0
check() {
  label=$1
  shift
  if "$@"; then
    printf 'OK %s\n' "$label"
  else
    printf 'FAIL %s\n' "$label"
    status=1
  fi
}

check 'project tests (CI)' bash -c 'python -m ruff check . && python -m ruff format --check . && python -m mypy && python -m pytest -m "not ollama" -rs && python -m bench --embedders hash --out /tmp/results.json --no-chart'
check 'tracked secrets' bash -c '! git ls-files -z | xargs -0 -r git grep -n -I -E "sk-|AKIA|ghp_|BEGIN PRIVATE KEY" -- && ! git ls-files | grep -E "(^|/)\.env($|\.)"'
check 'README sections' bash -c 'grep -Eq "^## Prova$" README.md && grep -Eq "^## (Numeri|Valutazione)$" README.md && grep -Eq "^## Limiti$" README.md'
check 'declared example command' grep -Fq 'python -m coach_rag.evidence coach --example' README.md
printf 'Exit code: %s\n' "$status"
exit "$status"
