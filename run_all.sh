#!/usr/bin/env bash
# Reproduce every development result and the report (about 1 hour on an Apple M5).
#   ./run_all.sh           reuse cached grid searches in results/cache
#   ./run_all.sh --clean   delete the cache first and recompute everything
# The one-off test evaluations are NOT part of this script; see README.md.
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

if [[ "${1:-}" == "--clean" ]]; then
  rm -rf results/cache
  echo "cache removed"
fi

for q in q1_data_leakage q2_classification q3_regression q4_trees_ensembles q5_model_selection; do
  log="results/${q%%_*}_run.log"
  echo "=== ${q} started $(date +%H:%M:%S)"
  if ! "$PY" -u -m "src.${q}" > "$log" 2>&1; then
    echo "!!! ${q} FAILED - last lines of ${log}:"
    tail -20 "$log"
    exit 1
  fi
  grep -E "^\[Q[0-9]\] done" "$log" || true
done

"$PY" -m src.key_numbers
(cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > /dev/null && latexmk -c > /dev/null)
echo "=== all done $(date +%H:%M:%S); report/main.pdf rebuilt"
