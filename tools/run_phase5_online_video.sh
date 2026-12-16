#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${RAV25_PYTHON:-/home/hatis/.venvs/rav25/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "Original WSL model Python is unavailable at $PYTHON_BIN" >&2
  exit 1
fi

echo "=== Phase 5A: Offline Video 4D Decomposed Reconstructor (OmniRe/OccAny-lite) ==="
"$PYTHON_BIN" tools/video_offline/reconstruct_video_4d.py \
  --nuscenes-scene scene-0103 \
  --max-frames 16 \
  --out-dir work/video_offline/demo_4d_v1

echo ""
echo "=== Phase 5B: Online Fast-Init Real-Time Runtime (Cached-CSR + FP16 + Streaming State) ==="
"$PYTHON_BIN" tools/online_stream/fast_occfusion_runtime.py \
  --config configs/OccFusion_infer_mini.py \
  --scene-name scene-0103 \
  --frames 6 \
  --fp16 \
  --out-dir work/online_stream/fast_init_benchmark_v1 \
  "$@"
