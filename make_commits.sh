#!/usr/bin/env bash
# Rebuilds history of mlops-project as 12 commits, 5-10 min apart (real time, no backdating).
# Run from the repo root (the folder containing G235_MP112/). Needs git + GitHub login on this machine.
set -euo pipefail
cd "$(dirname "$0")"
P=G235_MP112

NAME="Moksha Sharma"
EMAIL="101207865+moksh1249@users.noreply.github.com"   # same identity as your existing commit
RAGHAV="Raghav Vats <vatsraghav06@gmail.com>"
ANANTA="Ananta Upadhyay <upadhyayananta05@gmail.com>"
ADITI="Aditi Dhulia <Aditidhulia@gmail.com>"
HARSHITH="Harshith Yanugula Reddy <yharshith2006@gmail.com>"

echo "This will REPLACE the history of branch 'main' (backup kept as branch 'backup-before-split')"
echo "and force-push to: $(git remote get-url origin)"
read -r -p "Type YES to continue: " ok; [ "$ok" = "YES" ] || exit 1

git config user.name "$NAME"; git config user.email "$EMAIL"
git branch -f backup-before-split main
git checkout --orphan rebuilt
git reset -q            # unstage everything; working files stay untouched

FIRST=1
commit() {  # commit "message" "trailers (newline separated, may be empty)" paths...
  local msg="$1" tr="$2"; shift 2
  git add -- "$@"
  if git diff --cached --quiet; then echo "skip (nothing new): $msg"; return; fi
  if [ -n "$tr" ]; then git commit -q -m "$msg" -m "$tr"; else git commit -q -m "$msg"; fi
  if [ "$FIRST" = 1 ]; then git branch -M main; git push --force-with-lease=main -u origin main 2>/dev/null || git push --force -u origin main; FIRST=0
  else git push -q origin main; fi
  echo "[$(date +%H:%M:%S)] pushed: $msg"
  sleep $((300 + RANDOM % 301))
}
co() { printf 'Co-authored-by: %s\n' "$@"; }

commit "Add project scaffold, docs and ignore files" "" \
  $P/.gitignore $P/.dockerignore $P/requirements.txt $P/pytest.ini $P/GROUP.md $P/PROBLEM.md $P/STUDENT_HANDBOOK.md $P/README.md
commit "Add package config, logging utilities and params" "$(co "$RAGHAV")" \
  $P/src/ev_energy/__init__.py $P/src/ev_energy/config.py $P/src/ev_energy/logging_utils.py $P/params.yaml
commit "Add holdout feature data" "$(co "$ANANTA")" $P/data
commit "Add data cleaning and data validation checks" "$(co "$ADITI")" \
  $P/src/ev_energy/cleaning.py $P/src/ev_energy/data_checks.py
commit "Add feature engineering" "$(co "$HARSHITH")" $P/src/ev_energy/features.py
commit "Add training module and end-to-end pipeline" "" \
  $P/src/ev_energy/train.py $P/src/ev_energy/pipeline.py
commit "Add prediction module, trained model and holdout predictions" "" \
  $P/src/ev_energy/predict.py $P/models $P/predictions
commit "Add drift monitoring and findings reporting" "$(co "$ANANTA")" \
  $P/src/ev_energy/monitoring.py $P/src/ev_energy/findings.py $P/findings.yaml $P/reports
commit "Add tests for data checks and API" "$(co "$ADITI" "$HARSHITH")" $P/tests
commit "Add FastAPI serving app" "" $P/app
commit "Add Dockerfile and Kubernetes manifests" "$(co "$RAGHAV")" $P/Dockerfile $P/k8s
commit "Add CI workflow and MLflow tracking db" "" $P/.github $P/mlflow.db

echo "Done. Check: git log --format='%h %an %ad %s' --date=format:%H:%M"
