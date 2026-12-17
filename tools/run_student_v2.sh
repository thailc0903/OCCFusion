#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
py="${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}"
export RAV25_PYTHON="$py" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export URBAN_LOCAL_RADAR=0 URBAN_RADAR_SHRINK=0 URBAN_WEIGHTED_RADAR=0
export URBAN_AUDIT_ALERTS=1 URBAN_DEPTH_SUPPORT=0
export URBAN_FREE_BIAS=.6 URBAN_DYNAMIC_BIAS=.35 URBAN_CUDA_GRAPH=1
export URBAN_PREDECODE=1 URBAN_ROBUST_RADAR=1 URBAN_CONSENSUS=1
export URBAN_GUARD_NEIGHBORS=0 URBAN_ADAPTIVE_RADAR=0 URBAN_MOTION_GUARD=0 URBAN_EDGE_GUARD=0
export URBAN_PROPAGATE=0 URBAN_FOLIAGE_FILTER=0
version="${STUDENT_VERSION:-v2}"
case "$version" in
  v2) out=work/lab-next7; tuning=(--dice-weight 1.3) ;;
  v3) out=work/lab-next8; tuning=(--selective) ;;
  v4) out=work/lab-next9; tuning=(--selective --anchored) ;;
  v5) out=work/lab-next10; tuning=(--selective --anchored --spatial) ;;
  v6) out=work/lab-next11; tuning=(--selective --anchored --spatial --pedestrian-parent work/lab-next10/student-v5.pt) ;;
  *) exit 2 ;;
esac
old=work/lab-next6/student.pt
new="$out/student-$version.pt"
ref=work/lab-next6/eval-YkFFXP/part01.json
mkdir -p "$out" work/inference-worker
opts=(--paced --forecast --cuda-graph --robust-radar --consensus --free-bias .6 --dynamic-bias .35 --history 2 --mirror)
select_model() {
    export URBAN_WEIGHTED_RADAR=0 URBAN_DEPTH_SUPPORT=0 URBAN_GUARD_NEIGHBORS=0
    ck="$new"
    case "$1" in
      before) ck="$old" ;;
      after) export URBAN_DEPTH_SUPPORT=1 ;;
      weighted) export URBAN_DEPTH_SUPPORT=1 URBAN_WEIGHTED_RADAR=1 ;;
      *) echo "Unknown variant $1"; exit 2 ;;
    esac
    export URBAN_ADAPTIVE_RADAR=0 URBAN_MOTION_GUARD=0 URBAN_EDGE_GUARD=0
    if [[ "$version" != v2 && "$1" != before ]]; then export URBAN_GUARD_NEIGHBORS=1; fi
    if [[ "$version" == v4 && "$1" == weighted ]]; then export URBAN_ADAPTIVE_RADAR=1; fi
    export URBAN_PROPAGATE=0 URBAN_FOLIAGE_FILTER=0
    if [[ "$version" == v6 && "$1" != before ]]; then export URBAN_FOLIAGE_FILTER=1; fi
    if [[ "$version" == v6 && "$1" == weighted ]]; then export URBAN_PROPAGATE=1; fi
    if [[ "$version" =~ ^v[56]$ && "$1" != before ]]; then
      export URBAN_EDGE_GUARD=1
      if [[ "$1" == weighted ]]; then export URBAN_ADAPTIVE_RADAR=1 URBAN_MOTION_GUARD=1; fi
    fi
}
status=0
case "${1:-bench}" in
  bench)
    for file in "$old" "$ref" work/lab-next4/features/training.json work/lab-next5/train/features/training.json \
                data/trainval-eval/index.json data/trainval-eval/tables.json data/downloads/val.zip; do
      [[ -s "$file" ]] || { echo "Missing $file"; exit 1; }
    done
    "$py" -m pytest -q tests/test_student_v{2,3,4,5,6}.py tests/test_transfer.py tests/test_vru_eval.py tests/test_part1_vru.py
    exec 9>work/inference-worker/gpu.lock
    flock 9
    if [[ ! -s "$new" ]]; then
      fit=$(mktemp -d "$out/fit-XXXXXX")
      "$py" -u -m tools.urban_lab.stream_model "${opts[@]}" --features work/lab-next4/features \
        --rare work/lab-next5/train/features --init "$old" --refine --epochs 12 "${tuning[@]}" \
        --transpose --checkpoint "$fit/model.pt" --out "$fit/mini"
      cp "$fit/model.pt" "$new.tmp"
      mv "$new.tmp" "$new"
    fi
    run=$(mktemp -d "$out/eval-XXXXXX")
    echo "Output $run"
    for name in before after weighted; do
      select_model "$name"
      "$py" -u -m tools.urban_lab.stream_model "${opts[@]}" --checkpoint "$ck" --out "$run/$name"
    done
    "$py" -m tools.urban_lab.paired_eval "$run/before" "$run/after" "$run/weighted" --output "$run/mini.json"
    "$py" -u -m tools.urban_lab.trainval eval --partial --reference "$ref" --before "$old" \
      --after "$new" --out "$run/part01.json"
    printf '%s\n' "$run" >"$out/latest"
    ;;
  loaded|report)
    run=$(cat "$out/latest")
    [[ "$run" =~ ^$out/eval-[a-zA-Z0-9]+$ ]] || exit 1
    if [[ "$1" == loaded ]]; then
      shift
      if [[ $# == 0 ]]; then set -- before after weighted; fi
      for name in "$@"; do
        select_model "$name"
        qa=$(mktemp -d "$run/qa-$name-XXXXXX")
        export TRANSFER_QA_DIR="$qa" TRANSFER_REPLAY="$run/$name/stream.json" TRANSFER_CHECKPOINT="$PWD/$ck"
        echo "Next.js $name $qa"
        if bash tools/run_vru_eval.sh loaded; then
          touch "$qa/complete"
        else
          echo "FAILED $name see $qa/loaded.log"
          status=1
        fi
        basename "$qa" >"$run/web-$name.txt"
      done
    fi
    ;;
  *) echo 'Usage: bash tools/run_student_v2.sh bench|loaded|report'; exit 2 ;;
esac
"$py" -m tools.urban_lab.student_report "$run"
exit "$status"
