#!/usr/bin/env bash
# Adds the missing DVC data versioning, commits it with Raghav + Harshith as co-authors, and pushes.
set -euo pipefail
cd "$(dirname "$0")/G235_MP112"
# Find the venv's python (looks in the parent "python" folder, up to 3 levels deep)
PY=$(find ../.. -maxdepth 4 \( -path '*/Scripts/python.exe' -o -path '*/bin/python' \) 2>/dev/null | grep -i -E 'venv|env' | head -1 || true)
PY=${PY_OVERRIDE:-$PY}
[ -n "$PY" ] || { echo "No venv python found. Run:  PY_OVERRIDE=/path/to/venv/Scripts/python.exe bash add_dvc.sh"; exit 1; }
echo "Using Python: $PY"

"$PY" -m pip install dvc
"$PY" -m dvc init --subdir
"$PY" -m dvc add data/raw/train.csv data/raw/later.csv

git add .dvc data/raw/train.csv.dvc data/raw/later.csv.dvc data/raw/.gitignore
git status --short
git commit -q -m "Add DVC data versioning for training and later data" \
  -m "Co-authored-by: Raghav Vats <vatsraghav06@gmail.com>
Co-authored-by: Harshith Yanugula Reddy <yharshith2006@gmail.com>"
git push origin main
echo "Done."
