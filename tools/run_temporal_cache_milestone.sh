#!/usr/bin/env bash
# Fresh-output run. For interrupted runs use the explicit resume commands in docs.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

TEMPORAL_MODEL_PYTHON="${TEMPORAL_MODEL_PYTHON:-/home/hatis/.venvs/rav25/bin/python}"
export PYTHONDONTWRITEBYTECODE=1
export VIEWER_GPU_LOCK="${VIEWER_GPU_LOCK:-$PWD/work/inference-worker/gpu.lock}"

if [[ ! -x "$TEMPORAL_MODEL_PYTHON" ]]; then
  printf '%s\n' 'Original WSL model Python is unavailable; no GPU work started.' >&2
  exit 1
fi

# Preflight all destination paths before spending GPU time. Never adopt old runs.
"$TEMPORAL_MODEL_PYTHON" -B - <<'PY'
from pathlib import Path
for name in ('train_cache_pilot_v1', 'train_cache_minimum_v1', 'training_readiness_after_cache_v1'):
    path = Path('work/forecasting') / name
    if path.exists() and any(path.iterdir()):
        raise SystemExit(f'Output already exists: {path}. Use the documented resume commands.')
PY

"$TEMPORAL_MODEL_PYTHON" -B -m unittest discover -s tests -p test_temporal_cache_generation.py -v
"$TEMPORAL_MODEL_PYTHON" -B -m unittest discover -s tests -p test_forecasting.py -v
"$TEMPORAL_MODEL_PYTHON" -B -m unittest discover -s tests -p test_temporal_training_readiness.py -v

# Pilot must pass schema, SDK split, raw-input hashes and publication checks.
"$TEMPORAL_MODEL_PYTHON" -B tools/generate_temporal_cache.py \
  --execute --selection pilot --out-dir work/forecasting/train_cache_pilot_v1

"$TEMPORAL_MODEL_PYTHON" -B tools/generate_temporal_cache.py \
  --execute --selection minimum --out-dir work/forecasting/train_cache_minimum_v1

# Fresh CPU audit includes the old val caches and new train caches together.
CUDA_VISIBLE_DEVICES='' "$TEMPORAL_MODEL_PYTHON" -B tools/prepare_temporal_training.py \
  --extra-cache-root work/forecasting/train_cache_minimum_v1 \
  --out-dir work/forecasting/training_readiness_after_cache_v1

"$TEMPORAL_MODEL_PYTHON" -B - <<'PY'
import json
from pathlib import Path
root = Path('work/forecasting')
old = json.loads((root/'training_readiness_v1/readiness_report.json').read_bytes())
new = json.loads((root/'training_readiness_after_cache_v1/readiness_report.json').read_bytes())
expected = old['splits']['mini_train']['potential_windows_after_cache']
if new['splits']['mini_train']['ready_windows'] != expected or not new['validation']['unchanged_window_ids']:
    raise SystemExit('Post-cache readiness differs from the declared plan; inspect the new report.')
print(f"Cache milestone verified: {expected} training windows; validation unchanged. No temporal training executed.")
PY
