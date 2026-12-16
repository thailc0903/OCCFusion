#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${RAV25_PYTHON:-/home/hatis/.venvs/rav25/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  echo "Original WSL model Python is unavailable at $PYTHON_BIN" >&2
  exit 1
fi

echo "=== Phase 3: 3-Config Fusion (C+R / C+L / C+L+R) + Adverse Weather & Drift Stress-Test ==="
"$PYTHON_BIN" tools/benchmark_fusion_robustness.py \
  --configs CR,CL,CLR \
  --scenarios clean,rain_s2,rain_s3,fog_s2,cam_front_drop,extrinsic_drift_2deg \
  --frames 4 \
  --out-dir work/stress_test/fusion_robustness_v1 \
  "$@"
