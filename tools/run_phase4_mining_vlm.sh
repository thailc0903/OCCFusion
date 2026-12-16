#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${RAV25_PYTHON:-/home/hatis/.venvs/rav25/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "Original WSL model Python is unavailable at $PYTHON_BIN" >&2
  exit 1
fi

echo "=== Phase 4: 5-Axis Deterministic Hard-Case Mining + OpenAI GPT Vision Diagnosis ==="
"$PYTHON_BIN" tools/mining/hard_case_miner.py \
  --safety-report work/forecasting/safety_uq_v1/safety_uq_report.json \
  --out-dir work/mining/hard_cases_v1 \
  --top-k 5 \
  "$@"
