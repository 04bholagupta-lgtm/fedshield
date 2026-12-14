#!/usr/bin/env bash
# Reproduce every experiment in the report (resumable: re-run to continue).
# Usage: bash experiments/run_all.sh [workers]
set -euo pipefail
WORKERS="${1:-8}"
PY="${PYTHON:-python}"
cd "$(dirname "$0")/.."
for spec in main_dp main_nodp ablation_epsilon ablation_rigorous ablation_heterogeneity ablation_byzfrac ablation_fpr; do
  echo "=== $spec ===" >&2
  "$PY" -m fedshield sweep "experiments/specs/$spec.json" --output "results/raw/$spec.jsonl" --workers "$WORKERS"
done
"$PY" experiments/analyze.py
