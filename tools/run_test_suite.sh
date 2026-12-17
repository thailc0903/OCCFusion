#!/usr/bin/env bash
# Run from the canonical WSL checkout. Never use the live viewer database.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

mode="${1:-quick}"
case "$mode" in
  quick|unit|synthetic|mini|web|ui|all|e2e|e2e-gpu|gpu|audit-gpu) ;;
  *) echo 'Usage: bash tools/run_test_suite.sh [quick|unit|synthetic|mini|web|ui|all|e2e|e2e-gpu|gpu|audit-gpu]' >&2; exit 2 ;;
esac

mkdir -p work
out="$(mktemp -d "$PWD/work/test-suite-XXXXXX")"
echo "Test output: $out"
model="${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}"
web="${VIEWER_TEST_PYTHON:-$PWD/.venv-web/bin/python}"
export VIEWER_CONFIG="$PWD/web/viewer.config.json" VIEWER_STATE_ROOT="$out/state" VIEWER_START_WORKER=0
export RAV25_EVAL_OUTPUT="$out/replay"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset OPENAI_API_KEY
export PATH="$PWD/.cache/toolchains/node/bin:$PATH" NEXT_TELEMETRY_DISABLED=1
failed=0

run_check() {
  local name=$1
  shift
  echo "=== $name ==="
  local -a codes
  if "$@" 2>&1 | tee "$out/$name.log"; then
    codes=("${PIPESTATUS[@]}")
  else
    codes=("${PIPESTATUS[@]}")
    echo "Failed: $name (command=${codes[0]} tee=${codes[1]})" >&2
    failed=1
  fi
  printf '%s\t%s\t%s\n' "$name" "${codes[0]}" "${codes[1]}" >> "$out/exit-codes.tsv"
}

run_pytest() {
  local name=$1 python=$2 directory=$3
  shift 3
  run_check "$name" "$python" -m pytest -q -ra --tb=short --junitxml="$out/$name.xml" "$directory" "$@"
}

if [[ $mode == unit || $mode == quick || $mode == all ]]; then
  run_pytest unit "$model" tests
fi
if [[ $mode == synthetic || $mode == quick || $mode == all ]]; then
  run_pytest synthetic "$model" evals/synthetic
fi
if [[ $mode == mini || $mode == all ]]; then
  run_pytest mini "$model" evals/mini_val -s
fi
if [[ $mode == web || $mode == all ]]; then
  run_pytest web "$web" web/backend/tests
fi
if [[ $mode == ui || $mode == all || $mode == e2e || $mode == e2e-gpu ]]; then
  # TypeScript is portable. A WSL checkout may only have the Windows Node runtime.
  node_bin=node
  if ! command -v node >/dev/null && command -v node.exe >/dev/null; then
    node_bin=node.exe
  fi
  run_check typecheck "$node_bin" web/frontend/node_modules/typescript/bin/tsc \
    --project web/frontend/tsconfig.json --noEmit --incremental false
  if [[ $mode == e2e || $mode == e2e-gpu ]]; then
    groups=(review jobs benchmark csrf detection cameras detection-benchmark urban)
    if [[ $mode == e2e-gpu ]]; then
      groups+=(smoke detection-smoke)
    fi
    run_check e2e "$web" -u tools/run_next_e2e.py --groups "${groups[@]}"
  elif [[ -n ${VIEWER_URL:-} ]]; then
    export PLAYWRIGHT_JUNIT_OUTPUT_FILE="$out/ui.xml"
    run_check ui npm --prefix web/frontend run test:e2e -- pipeline-v2.spec.ts --reporter=list,junit --output="$out/ui"
  elif [[ $mode == ui ]]; then
    echo 'Set VIEWER_URL to a running QA frontend for Playwright.' >&2
    failed=1
  else
    echo 'Playwright skipped (set VIEWER_URL to a running QA frontend to include it).'
  fi
fi
if [[ $mode == gpu ]]; then
  export RAV25_GPU_OUTPUT="$out"
  mkdir -p work/inference-worker
  gpu=(flock -w 14400 work/inference-worker/gpu.lock)
  run_check online "${gpu[@]}" "$model" -u tools/online_stream/fast_occfusion_runtime.py \
    --frames 6 --fp16 --out-dir "$out/online"
  # CenterPoint acquires the worker lock itself.
  run_check detection env RAV25_WAIT_FOR_GPU=1 "$model" -u tools/benchmark_detection.py --out-dir "$out/detection"
  occupancy() {
    local rc=0
    "${gpu[@]}" "$model" -u tools/benchmark_occupancy.py --verify-reference \
      --gt-root data/nuscenes/occ_samples/nuscenes_occ/samples --out-dir "$out/occupancy" || rc=$?
    # Exit 2 is acceptable only for a partial result. The audit checks both omissions.
    if [[ $rc == 2 && -f "$out/occupancy/benchmark_report.json" ]]; then
      echo 'Partial occupancy result. Checking exact missing tokens and reference metrics in audit.'
      return 0
    fi
    return "$rc"
  }
  run_check occupancy occupancy
  for device in cpu cuda:0; do
    name=temporal
    lock=("${gpu[@]}")
    if [[ $device == cpu ]]; then name=temporal-cpu; lock=(); fi
    run_check "$name" env RAV25_TEMPORAL_DEVICE="$device" RAV25_TEMPORAL_REPORT="$out/$name.json" \
      "${lock[@]}" "$model" -m pytest -q -s evals/mini_val/test_temporal_replay.py --junitxml="$out/$name.xml"
  done
  run_check stress "${gpu[@]}" "$model" -u tools/benchmark_fusion_robustness.py --out-dir "$out/stress"
fi
if [[ $mode == gpu || $mode == audit-gpu ]]; then
  : "${RAV25_GPU_OUTPUT:?Set RAV25_GPU_OUTPUT to a completed GPU benchmark directory}"
  run_pytest gpu-audit "$model" evals/gpu
fi
echo "Test output: $out"
exit "$failed"
