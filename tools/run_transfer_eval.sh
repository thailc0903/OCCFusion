#!/usr/bin/env bash
# Launch from the repo root. New results are isolated from the two parent runs.
set -euo pipefail
py="${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}"
export RAV25_PYTHON="$py" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export URBAN_RADAR_SHRINK=0 URBAN_LOCAL_RADAR=0 URBAN_AUDIT_ALERTS=1
export URBAN_FREE_BIAS=.6 URBAN_DYNAMIC_BIAS=.35 URBAN_CUDA_GRAPH=1
export URBAN_PREDECODE=1 URBAN_ROBUST_RADAR=1 URBAN_CONSENSUS=1
out=work/lab-next6
vru=work/lab-next4/vru.pt
rare=work/lab-next5/rare.pt
student="$out/student.pt"
ref=work/lab-next5/eval-pQkNCQ/part01.json
mkdir -p "$out" work/inference-worker
opts=(--paced --forecast --cuda-graph --robust-radar --consensus --free-bias .6 --dynamic-bias .35 --history 2 --mirror)
case "${1:-bench}" in
  bench)
    for file in "$vru" "$rare" "$ref" work/lab-next4/features/training.json \
      work/lab-next5/train/features/training.json data/downloads/val.zip data/trainval-eval/index.json; do
      [[ -s "$file" ]] || { echo "Missing $file"; exit 1; }
    done
    "$py" -m pytest -q tests/test_transfer.py tests/test_part1_vru.py tests/test_vru_eval.py tests/test_urban_stream_upgrade.py
    exec 9>work/inference-worker/gpu.lock
    flock 9
    if [[ ! -s "$student" ]]; then
      fit=$(mktemp -d "$out/fit-XXXXXX")
      "$py" -u -m tools.urban_lab.stream_model "${opts[@]}" --features work/lab-next4/features \
        --rare work/lab-next5/train/features --init "$rare" --mentor "$vru" --epochs 16 \
        --dice-weight 1.3 --transpose --checkpoint "$fit/student.pt" --out "$fit/mini"
      cp -- "$fit/student.pt" "$student"
    fi
    run=$(mktemp -d "$out/eval-XXXXXX")
    echo "Output $run"
    for name in vru rare student local; do
      export URBAN_LOCAL_RADAR=0
      case "$name" in
        vru) ck="$vru" ;;
        rare) ck="$rare" ;;
        student) ck="$student" ;;
        local) ck="$student"; export URBAN_LOCAL_RADAR=1 ;;
      esac
      "$py" -u -m tools.urban_lab.stream_model "${opts[@]}" --checkpoint "$ck" --out "$run/$name"
    done
    "$py" -m tools.urban_lab.paired_eval "$run/vru" "$run/rare" "$run/student" "$run/local" --output "$run/mini.json"
    "$py" -u -m tools.urban_lab.trainval eval --partial --reference "$ref" --before "$rare" \
      --after "$student" --out "$run/part01.json"
    "$py" -m tools.urban_lab.transfer_report "$run"
    printf '%s\n' "$run" > "$out/latest"
    ;;
  loaded|report)
    run=$(cat "$out/latest")
    [[ "$run" =~ ^work/lab-next6/eval-[a-zA-Z0-9]+$ ]] || exit 1
    status=0
    if [[ "$1" == loaded ]]; then
      shift
      if [[ $# == 0 ]]; then set -- vru rare student local; fi
      for name in "$@"; do
        export URBAN_LOCAL_RADAR=0
        case "$name" in
          vru) ck="$vru" ;;
          rare) ck="$rare" ;;
          student) ck="$student" ;;
          local) ck="$student"; export URBAN_LOCAL_RADAR=1 ;;
          *) exit 2 ;;
        esac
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
    "$py" -m tools.urban_lab.transfer_report "$run"
    exit "$status"
    ;;
  *) echo 'Usage: bash tools/run_transfer_eval.sh bench|loaded|report'; exit 2 ;;
esac
