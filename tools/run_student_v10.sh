#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export RAV25_PYTHON="${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NEXT_TELEMETRY_DISABLED=1
export URBAN_PREDECODE=1 URBAN_ROBUST_RADAR=1 URBAN_CONSENSUS=1 URBAN_CUDA_GRAPH=1
export URBAN_FREE_BIAS=.6 URBAN_DYNAMIC_BIAS=.35 URBAN_LOCAL_RADAR=0 URBAN_RADAR_SHRINK=0
export URBAN_WEIGHTED_RADAR=1 URBAN_ADAPTIVE_RADAR=0 URBAN_MOTION_GUARD=0 URBAN_PROPAGATE=1 URBAN_DIAGONAL=1
export URBAN_AUDIT_ALERTS=1 URBAN_DEPTH_SUPPORT=1 URBAN_GUARD_NEIGHBORS=1 URBAN_EDGE_GUARD=1 URBAN_FOLIAGE_FILTER=1
export URBAN_SOAK_SECONDS="${URBAN_SOAK_SECONDS:-300}"
export URBAN_EXTENDED=1 URBAN_THIN_FILTER=1 URBAN_FUSED_LABELS=0
out=work/lab-next13
parent=work/lab-next12/eval-rBa7Ce
mkdir -p "$out" work/inference-worker
case "$1" in
  loaded)
    [[ "$2" =~ ^(v9|v10[a-z])$ ]]
    run="$out/$2"
    ck="$run/model.pt"
    if [[ "$2" == v9 ]]; then
      run="$parent/v9"; ck="$parent/v8.pt"
      export URBAN_EXTENDED=0 URBAN_THIN_FILTER=0
    else
      export URBAN_FUSED_LABELS=1 URBAN_QA_LOCAL_STATE=1
      export URBAN_EXTENDED=$("$RAV25_PYTHON" -c 'import json,sys; print(int(json.load(open(sys.argv[1]))["extended"]))' "$run/stream.json")
    fi
    export TRANSFER_REPLAY="$run/stream.json" TRANSFER_CHECKPOINT="$PWD/$ck"
    qa=$(mktemp -d "$out/qa-$2-XXXXXX")
    export TRANSFER_QA_DIR="$qa"
    echo "$qa"
    echo "$URBAN_SOAK_SECONDS" >"$qa/seconds"
    bash tools/run_vru_eval.sh loaded
    touch "$qa/complete"
    ;;
  bench)
    exec 9>work/inference-worker/gpu.lock
    flock 9
    "$RAV25_PYTHON" -u -m tools.urban_lab.student_v10
    ;;
  report) "$RAV25_PYTHON" -m tools.urban_lab.report_v10 ;;
  *) exit 2 ;;
esac
