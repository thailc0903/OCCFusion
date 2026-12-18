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
export URBAN_NATIVE_HORIZON=1 URBAN_RADAR_SIGMA=1.9 URBAN_PERSISTENT_MARGIN=1
out=work/lab-next15
mkdir -p "$out" work/inference-worker
case "$1" in
  loaded)
    [[ "$2" =~ ^v12[a-z]$ ]]
    run="$out/$2"
    export TRANSFER_REPLAY="$run/stream.json" TRANSFER_CHECKPOINT="$PWD/$run/model.pt"
    "$RAV25_PYTHON" - "$run" <<'PY'
from pathlib import Path
import json,sys,hashlib
folder = Path(sys.argv[1])
run = json.loads((folder/'stream.json').read_bytes())
proof = json.loads((folder/'verified.json').read_bytes())
forecast = json.loads((folder/'forecast_verified.json').read_bytes())
if (not run['persistent_margin'] or run['radar_sigma']!=1.9 or forecast['sha256']!=run['sha256']
        or forecast['matched']!=81*200*200*16 or forecast['radar_sigma']!=run['radar_sigma']
        or not run['slow_fill'] or not run['vehicle_margin'] or run['geometry']
        or run['sha256']!=hashlib.sha256((folder/'model.pt').read_bytes()).hexdigest()
        or proof!=dict(sha256=run['sha256'],matched=81*200*200*16)):
    raise ValueError('Expected verified v12 candidate with vehicle margin')
PY
    echo "$2" >"$out/selected"
    qa=$(mktemp -d "$out/qa-$2-XXXXXX")
    export TRANSFER_QA_DIR="$qa"
    echo "$qa"
    echo "$URBAN_SOAK_SECONDS" >"$qa/seconds"
    status=0
    bash tools/run_vru_eval.sh loaded || status=$?
    if ((status==0)); then touch "$qa/complete"; fi
    "$RAV25_PYTHON" -m tools.urban_lab.report_v12
    exit "$status"
    ;;
  train|bench|verify|paired|dual|probe)
    exec 9>work/inference-worker/gpu.lock
    flock 9
    case "$1" in
      paired) "$RAV25_PYTHON" -m tools.urban_lab.paired_v12 ;;
      dual) "$RAV25_PYTHON" -m tools.urban_lab.dual_v12 ;;
      probe) URBAN_RADAR_SIGMA=1.55 URBAN_PERSISTENT_MARGIN=0 "$RAV25_PYTHON" -m tools.urban_lab.probe_v12 ;;
      train) "$RAV25_PYTHON" -u -m tools.urban_lab.student_v12 train ;;
      verify) [[ "$2" =~ ^v12[cd]$ ]]; "$RAV25_PYTHON" -m tools.urban_lab.verify_v10 "$out/$2" ;;
      bench)
        shift
        if (($#==0)); then set -- v12a v12b v12c v12d; fi
        for model in "$@"; do
          [[ "$model" =~ ^v12[abcd]$ ]]
          if [[ "$model" =~ ^v12[ab]$ ]]; then
            URBAN_PERSISTENT_MARGIN=0 URBAN_RADAR_SIGMA=1.55 "$RAV25_PYTHON" -u -m tools.urban_lab.student_v12 "$model"
          else
            "$RAV25_PYTHON" -u -m tools.urban_lab.student_v12 "$model"
          fi
        done ;;
    esac
    ;;
  report) "$RAV25_PYTHON" -m tools.urban_lab.report_v12 ;;
  *) exit 2 ;;
esac
