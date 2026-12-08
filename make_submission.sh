#!/usr/bin/env bash
# Build the submission archive CENG463_Midterm_<StudentID>.zip in dist/.
#   ./make_submission.sh <StudentID>            include the raw data (about 10 MB compressed)
#   ./make_submission.sh <StudentID> --no-data  leave data/raw out (README has download commands)
set -euo pipefail
cd "$(dirname "$0")"

id="${1:-}"
if [[ -z "$id" ]]; then
  echo "usage: ./make_submission.sh <StudentID> [--no-data]"; exit 1
fi
name="CENG463_Midterm_${id}"

# ---- checks (warnings only)
todos=$(grep -c 'studenttodo{' report/main.tex || true)
[[ "$todos" -gt 0 ]] && echo "WARNING: report/main.tex still has $todos lines with TODO (student) markers"
[[ -f results/tables/q5_test_metrics.csv ]] || echo "WARNING: Q5 final test not run yet"
[[ -f results/tables/q3_test_metrics.csv ]] || echo "WARNING: Q3 final test not run yet"
[[ report/main.pdf -nt report/main.tex ]] || echo "WARNING: report/main.pdf is older than main.tex - recompile"

# ---- collect files
files=(README.md requirements.txt run_all.sh make_submission.sh .gitignore
       report/main.tex report/main.pdf src results/tables results/figures results/splits
       results/predictions results/environment.txt results/environment.json results/key_numbers.md)
for f in results/*_summary.json results/q2_best_configs.json results/q4_best_configs.json \
         results/q5_frozen.json results/q5_test_done.json; do
  [[ -f "$f" ]] && files+=("$f")
done
[[ "${2:-}" == "--no-data" ]] || files+=(data/raw)

mkdir -p dist
rm -f "dist/${name}.zip"
zip -qr -X "dist/${name}.zip" "${files[@]}" -x '*/__pycache__/*' '*.pyc' '*.DS_Store'
echo "built dist/${name}.zip ($(du -h "dist/${name}.zip" | cut -f1))"
