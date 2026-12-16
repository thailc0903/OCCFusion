#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${RAV25_PYTHON:-/home/hatis/.venvs/rav25/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "Original WSL model Python is unavailable at $PYTHON_BIN" >&2
  exit 1
fi

echo "=== Phase 2: 5-Check Physics Guard + Conformal UQ (alpha-OCC) + 4D Risk Field ==="
"$PYTHON_BIN" tools/run_phase2_safety_uq.py \
  --val-manifest work/forecasting/training_readiness_after_cache_v1/validation_manifest.json \
  --out-dir work/forecasting/safety_uq_v1 \
  --alpha 0.10 \
  "$@"
