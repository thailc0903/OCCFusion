#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}"
export RAV25_PYTHON="$py" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export URBAN_PREDECODE=1 URBAN_ROBUST_RADAR=1 URBAN_CONSENSUS=1 URBAN_CUDA_GRAPH=1
export URBAN_FREE_BIAS=.6 URBAN_DYNAMIC_BIAS=.35 URBAN_LOCAL_RADAR=0 URBAN_RADAR_SHRINK=0
export URBAN_WEIGHTED_RADAR=1 URBAN_ADAPTIVE_RADAR=1 URBAN_MOTION_GUARD=1 URBAN_PROPAGATE=1
export URBAN_AUDIT_ALERTS=1 URBAN_DEPTH_SUPPORT=1 URBAN_GUARD_NEIGHBORS=1 URBAN_EDGE_GUARD=1 URBAN_FOLIAGE_FILTER=1
export URBAN_DIAGONAL=0
out=work/lab-next12
mkdir -p "$out" work/inference-worker
if [[ "$1" == bench ]]; then
  exec 9>work/inference-worker/gpu.lock
  flock 9
  run=$(mktemp -d "$out/eval-XXXXXX")
  echo "$run"
  "$py" -m tools.urban_lab.student_trials "$run"
  for v in v7 v8; do
    "$py" -u -m tools.urban_lab.stream_model --paced --forecast --cuda-graph --robust-radar --consensus --free-bias .6 --dynamic-bias .35 --history 2 --mirror --checkpoint "$run/$v.pt" --out "$run/$v"
    "$py" -u -m tools.urban_lab.trainval eval --partial --reference work/lab-next11/eval-v96d4h/part01.json --before work/lab-next11/student-v6.pt --after "$run/$v.pt" --out "$run/$v/part01.json"
  done
  echo "$run" >"$out/latest"
elif [[ "$1" == flow || "$1" == loaded ]]; then
  run=$(cat "$out/latest")
  [[ "$run" =~ ^work/lab-next12/eval-[a-zA-Z0-9]+$ && "$2" =~ ^v[789]$ ]]
  ck="$run/$2.pt"
  if [[ "$2" == v9 ]]; then
    ck="$run/v8.pt"
    export URBAN_DIAGONAL=1 URBAN_ADAPTIVE_RADAR=0 URBAN_MOTION_GUARD=0
  fi
  if [[ "$1" == flow ]]; then
    [[ "$2" == v9 ]]
    exec 9>work/inference-worker/gpu.lock
    flock 9
    "$py" -u -m tools.urban_lab.stream_model --paced --forecast --cuda-graph --robust-radar --consensus --free-bias .6 --dynamic-bias .35 --history 2 --mirror --checkpoint "$ck" --out "$run/v9"
    cmp "$run/v8/stream-labels.npy" "$run/v9/stream-labels.npy"
    exit 0
  fi
  qa=$(mktemp -d "$run/qa-$2-XXXXXX")
  echo "$qa"
  export TRANSFER_QA_DIR="$qa" TRANSFER_CHECKPOINT="$PWD/$ck" TRANSFER_REPLAY="$run/$2/stream.json"
  bash tools/run_vru_eval.sh loaded
  touch "$qa/complete"
else
  exit 2
fi
