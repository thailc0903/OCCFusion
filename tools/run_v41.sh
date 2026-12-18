#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p work/v41
py="${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NEXT_TELEMETRY_DISABLED=1
export URBAN_PREDECODE=1 URBAN_ROBUST_RADAR=1 URBAN_CONSENSUS=1 URBAN_CUDA_GRAPH=1
export URBAN_FREE_BIAS=.6 URBAN_DYNAMIC_BIAS=.35 URBAN_LOCAL_RADAR=0 URBAN_RADAR_SHRINK=0
export URBAN_WEIGHTED_RADAR=1 URBAN_ADAPTIVE_RADAR=0 URBAN_MOTION_GUARD=0 URBAN_PROPAGATE=1 URBAN_DIAGONAL=1
export URBAN_AUDIT_ALERTS=1 URBAN_DEPTH_SUPPORT=1 URBAN_GUARD_NEIGHBORS=1 URBAN_EDGE_GUARD=1 URBAN_FOLIAGE_FILTER=1
export URBAN_EXTENDED=1 URBAN_THIN_FILTER=1 URBAN_FUSED_LABELS=1 URBAN_QA_LOCAL_STATE=1
export URBAN_SOAK_SECONDS="${URBAN_SOAK_SECONDS:-1800}"
export URBAN_SLOW_FILL=1 URBAN_GEOMETRY=0 URBAN_VEHICLE_MARGIN=1

export URBAN_NATIVE_HORIZON=1 URBAN_RADAR_SIGMA=1.9 URBAN_PERSISTENT_MARGIN=1

case "${1:-}" in
  train) "$py" -m tools.urban_lab.gru_v41 2>&1 | tee work/v41/train.log ;;
  eval) "$py" -m tools.urban_lab.eval_gru_v41 2>&1 | tee work/v41/eval.log ;;
  long|short)
    unset DRONE_V4_FLOW DRONE_V4_ROLL
    export DRONE_V4_GRU="$PWD/work/v41/gru.pt" DRONE_V41_GAIN=1 DRONE_V41_LANES=32
    export DRONE_V41_PACK_WS="${DRONE_V41_PACK_WS:-1}"
    export DRONE_QA_COUNT=301
    if [[ $1 == long ]]; then export DRONE_QA_COUNT=18001; fi
    out=$(mktemp -d work/drone-v41-XXXXXXXX)
    echo "$out"
    cp work/v41/training.json "$out/"
    status=0
    modes=(udp ws)
    case "${2:-both}" in
      udp|ws) modes=("$2") ;;
      both) ;;
      *) echo 'Expected udp, ws or both' >&2; exit 2 ;;
    esac
    for mode in "${modes[@]}"; do
      echo "Starting $mode"
      priority=0
      if [[ "$mode" == udp ]]; then priority="${DRONE_V42_UDP_PRIORITY:-0}"; fi
      DRONE_V42_PRIORITY="$priority" bash tools/run_v4_eval.sh "$mode" 2>&1 | tee "$out/$mode.log" || status=1
      qa=$(sed -n 's/^drone \(.*\/drone-qa-[a-zA-Z0-9_-]*\)$/\1/p' "$out/$mode.log" | tail -1)
      if [[ -n "$qa" && -f "$qa/cadence.json" ]]; then
        cp "$qa/cadence.json" "$out/$mode.json"
        for kind in timeline render summary; do
          if [[ -f "$qa/$kind.json" ]]; then cp "$qa/$kind.json" "$out/$mode-$kind.json"; fi
        done
      else
        echo "Missing timing evidence for $mode" >&2
        status=1
      fi
    done
    if [[ -f "$out/udp.json" && -f "$out/ws.json" ]]; then
      .venv-web/bin/python -m tools.drone_soak_report "$out" || status=1
    fi
    exit "$status" ;;
  *) echo 'Usage: bash tools/run_v41.sh {train|eval|short|long}' >&2; exit 2 ;;
esac
