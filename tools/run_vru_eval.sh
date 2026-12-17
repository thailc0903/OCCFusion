#!/usr/bin/env bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NEXT_TELEMETRY_DISABLED=1
export PATH="$PWD/.cache/toolchains/node/bin:$PATH"
py="${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}"
k=work/lab-next4
base=work/lab-next2/rot.pt
mkdir -p "$k" work/inference-worker
opts=(--paced --forecast --cuda-graph --robust-radar --consensus --free-bias .6 --dynamic-bias .35 --history 2 --mirror)
case "${1:-mini}" in
  mini)
    exec 9>work/inference-worker/gpu.lock
    flock 9
    if [[ ! -s "$k/features/training.json" ]]; then
      "$py" -m tools.urban_lab.stream_features --history 2 --out "$k/features"
    fi
    test "$(cat "$k/features/history.json")" = 2
    for run in baseline vru shrink; do
      [[ ! -e "$k/$run/stream.json" ]] || continue
      extra=()
      export URBAN_RADAR_SHRINK=0
      ck="$k/vru.pt"
      if [[ "$run" == baseline ]]; then
        ck="$base"
      elif [[ "$run" == vru && ! -s "$ck" ]]; then
        extra=(--features "$k/features" --init "$base" --epochs 48 --vru --transpose --dice-weight 1.3)
      elif [[ "$run" == shrink ]]; then
        export URBAN_RADAR_SHRINK=1
      fi
      "$py" -u -m tools.urban_lab.stream_model "${opts[@]}" "${extra[@]}" --checkpoint "$ck" --out "$k/$run"
    done
    "$py" -m tools.urban_lab.paired_eval "$k/baseline" "$k/vru" "$k/shrink" --output "$k/paired.json"
    "$py" - "$k/paired.json" <<'PY'
import json,sys
for r in json.load(open(sys.argv[1]))['runs']:
    print(r['directory'],{k:r[k] for k in ('semantic_miou','response_ms_p95','missed')},
          {k:r['class_iou'][k] for k in ('pedestrian','motorcycle','bicycle')},
          {k:r['flow'][k] for k in ('pooled_dynamic_epe_mps','ADE_m','FDE_m')})
PY
    ;;
  loaded)
    export VIEWER_TEST_LIVE=1 VIEWER_LONG_REPLAY=1 URBAN_HISTORY=2 URBAN_MIRROR=1
    replay="$k/shrink/stream.json"
    if [[ -n "${TRANSFER_QA_DIR:-}" ]]; then
      k="$TRANSFER_QA_DIR"
      replay="${TRANSFER_REPLAY:?}"
      export URBAN_CHECKPOINT="${TRANSFER_CHECKPOINT:?}" URBAN_RADAR_SHRINK=0
    else
      export URBAN_CHECKPOINT="$PWD/$k/vru.pt" URBAN_RADAR_SHRINK=1
    fi
    export VIEWER_URBAN_LAB_ROOT="$PWD/$k/candidate"
    lab=work/urban-lab-tqlAlS
    "$py" -m tools.urban_lab.view --lab "$lab/urban" --preview "$lab/preview" --video "$lab/video-offline" \
      --stress work/test-suite-a6cATk/stress/robustness_report.json --stream "$replay" \
      --out "$k/review.html" --publish "$k/candidate"
    # One busy CPU process throughout the run. No synthetic GPU work.
    "$py" -u - >"$k/load.log" <<'PY' &
import hashlib,time
data=bytes(1024*1024)
while True:
    start=time.monotonic()
    count=0
    while time.monotonic()-start<1:
        hashlib.sha256(data).digest()
        count+=1
    print(f'{time.monotonic()} {time.process_time()} {count}')
PY
    load_pid=$!
    trap 'kill "$load_pid" 2>/dev/null || true' EXIT
    sleep 2
    build_args=()
    if [[ -n "${URBAN_QA_BUILD:-}" ]]; then
      build_args=(--frontend "$URBAN_QA_BUILD")
    fi
    .venv-web/bin/python tools/run_next_e2e.py --groups urban "${build_args[@]}" | tee "$k/loaded.log"
    kill -0 "$load_pid"
    sleep 2
    "$py" - "$k" <<'PY'
from pathlib import Path
import sys,json,numpy as np
k=Path(sys.argv[1])
qa=Path(next(s[6:] for s in (k/'loaded.log').read_text().splitlines() if s.startswith('urban /')))
result=json.loads(next(s[13:] for s in (qa/'playwright.log').read_text().splitlines() if s.startswith('Live cadence ')))
t=np.loadtxt(k/'load.log',ndmin=2)
assert np.max(np.diff(t[:,1]))>0 and np.all(t[:,2]>0)
print('Hz',1000/np.mean(np.diff(result['shown'])),'ms p50/p95/max',np.percentile(result['delays'],[50,95,100]))
print('CPU seconds',t[-1,1]-t[0,1],'wall seconds',t[-1,0]-t[0,0], 'evidence',qa)
PY
    ;;
  *) echo 'Use mini or loaded'; exit 1 ;;
esac
