#!/usr/bin/env bash
# Phase 1 milestone launcher: unit tests -> GPU 4D Temporal + Multi-Source Flow training & 3-tier evaluation.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

TEMPORAL_MODEL_PYTHON="${TEMPORAL_MODEL_PYTHON:-/home/hatis/.venvs/rav25/bin/python}"
OUT_DIR="${PHASE1_OUT_DIR:-work/forecasting/temporal_4d_v2}"
export PYTHONDONTWRITEBYTECODE=1
export VIEWER_GPU_LOCK="${VIEWER_GPU_LOCK:-$PWD/work/inference-worker/gpu.lock}"

if [[ ! -x "$TEMPORAL_MODEL_PYTHON" ]]; then
  printf '%s\n' 'WSL model Python (/home/hatis/.venvs/rav25/bin/python) is unavailable.' >&2
  exit 1
fi

if [[ -e "$OUT_DIR" ]] && [[ -n "$(ls -A "$OUT_DIR" 2>/dev/null || true)" ]]; then
  printf 'Output directory already exists: %s (choose a new PHASE1_OUT_DIR)\n' "$OUT_DIR" >&2
  exit 1
fi

echo "=== [1/3] Running Phase 1 + Regression Unit Tests ==="
"$TEMPORAL_MODEL_PYTHON" -B -m unittest discover -s tests -p 'test_temporal_4d_flow.py' -v
"$TEMPORAL_MODEL_PYTHON" -B -m unittest discover -s tests -p 'test_forecasting.py' -v
"$TEMPORAL_MODEL_PYTHON" -B -m unittest discover -s tests -p 'test_temporal_training_readiness.py' -v
"$TEMPORAL_MODEL_PYTHON" -B -m unittest discover -s tests -p 'test_temporal_cache_generation.py' -v

echo "=== [2/3] Training & Evaluating 4D Temporal Occupancy + Multi-Source Flow (147 train / 26 val) ==="
"$TEMPORAL_MODEL_PYTHON" -B tools/train_temporal_4d.py \
  --out-dir "$OUT_DIR" \
  --device cuda:0 \
  --epochs 14 \
  --batch-size 2 \
  --lr 8e-4

echo "=== [3/3] Verifying Phase 1 Report & Artifacts ==="
"$TEMPORAL_MODEL_PYTHON" -B - "$OUT_DIR" <<'PY'
import json, sys
from pathlib import Path

out = Path(sys.argv[1])
rep = json.loads((out / 'temporal_4d_report.json').read_bytes())
assert rep['status'] == 'complete'
assert rep['splits']['train_windows'] == 147
assert rep['splits']['val_windows'] == 26
assert rep['splits']['persistence_v1_exact_confusion_match'] is True
print('\n=== PHASE 1 SUMMARY TABLE (26 mini_val windows) ===')
for row in rep['summary_table']:
    print(
        f"{row['tier']:20s} | mean IoU={row['mean_occupancy_iou_pct']:.2f}% "
        f"| mean mIoU={row['mean_semantic_miou_pct']:.2f}% "
        f"| dyn EPE={row['dynamic_epe_mps']:.3f} (mov={row['moving_epe_mps']:.3f}) m/s "
        f"| ADE={row['ADE_m']:.3f} (mov={row['moving_ADE_m']:.3f}) m "
        f"| FDE={row['FDE_m']:.3f} (mov={row['moving_FDE_m']:.3f}) m"
    )
PY
