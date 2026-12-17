#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export RAV25_PYTHON="${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NEXT_TELEMETRY_DISABLED=1
export URBAN_PREDECODE=1 URBAN_ROBUST_RADAR=1 URBAN_CONSENSUS=1 URBAN_CUDA_GRAPH=1
export URBAN_FREE_BIAS=.6 URBAN_DYNAMIC_BIAS=.35 URBAN_LOCAL_RADAR=0 URBAN_RADAR_SHRINK=0
export URBAN_WEIGHTED_RADAR=1 URBAN_ADAPTIVE_RADAR=0 URBAN_MOTION_GUARD=0 URBAN_PROPAGATE=1 URBAN_DIAGONAL=1
export URBAN_AUDIT_ALERTS=1 URBAN_DEPTH_SUPPORT=1 URBAN_GUARD_NEIGHBORS=1 URBAN_EDGE_GUARD=1 URBAN_FOLIAGE_FILTER=1
export URBAN_EXTENDED=1 URBAN_THIN_FILTER=1 URBAN_FUSED_LABELS=1 URBAN_QA_LOCAL_STATE=1
export URBAN_SOAK_SECONDS="${URBAN_SOAK_SECONDS:-1800}"
export URBAN_SLOW_FILL=1 URBAN_GEOMETRY=0 URBAN_VEHICLE_MARGIN=1
out=work/lab-next14
mkdir -p "$out" work/inference-worker
case "$1" in
  loaded)
    [[ "$2" =~ ^v11[a-z]$ ]]
    run="$out/$2"
    export TRANSFER_REPLAY="$run/stream.json" TRANSFER_CHECKPOINT="$PWD/$run/model.pt"
    "$RAV25_PYTHON" - "$run" <<'PY'
from pathlib import Path
import json,sys,hashlib
folder = Path(sys.argv[1])
run = json.loads((folder/'stream.json').read_bytes())
proof = json.loads((folder/'verified.json').read_bytes())
if (not run['slow_fill'] or not run['vehicle_margin'] or run['geometry']
        or run['sha256']!=hashlib.sha256((folder/'model.pt').read_bytes()).hexdigest()
        or proof!=dict(sha256=run['sha256'],matched=81*200*200*16)):
    raise ValueError('Expected verified v11 candidate with vehicle margin')
PY
    echo "$2" >"$out/selected"
    qa=$(mktemp -d "$out/qa-$2-XXXXXX")
    export TRANSFER_QA_DIR="$qa"
    echo "$qa"
    echo "$URBAN_SOAK_SECONDS" >"$qa/seconds"
    status=0
    bash tools/run_vru_eval.sh loaded || status=$?
    if ((status==0)); then touch "$qa/complete"; fi
    "$RAV25_PYTHON" -m tools.urban_lab.report_v11
    exit "$status"
    ;;
  train|bench|verify)
    exec 9>work/inference-worker/gpu.lock
    flock 9
    case "$1" in
      train) "$RAV25_PYTHON" -u -m tools.urban_lab.student_v11 train ;;
      verify) [[ "$2" =~ ^v11[cde]$ ]]; "$RAV25_PYTHON" -m tools.urban_lab.verify_v10 "$out/$2" ;;
      bench)
        shift
        if (($#==0)); then set -- v11a v11b v11c v11d v11e; fi
        for model in "$@"; do
          [[ "$model" =~ ^v11[abcde]$ ]]
          if [[ "$model" =~ ^v11[ab]$ ]]; then
            URBAN_GEOMETRY=1 URBAN_VEHICLE_MARGIN=0 "$RAV25_PYTHON" -u -m tools.urban_lab.student_v11 "$model"
          else
            "$RAV25_PYTHON" -u -m tools.urban_lab.student_v11 "$model"
          fi
        done ;;
    esac
    ;;
  report) "$RAV25_PYTHON" -m tools.urban_lab.report_v11 ;;
  *) exit 2 ;;
esac
