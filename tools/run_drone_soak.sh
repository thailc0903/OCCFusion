#!/usr/bin/env bash
# One session per mode. Preserve both timing reports even if a deadline fails.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NEXT_TELEMETRY_DISABLED=1
export DRONE_QA_SINGLE=1 DRONE_QA_LIVE=1 DRONE_QA_LOSS=0 DRONE_QA_STRICT=1 DRONE_KEEP_WARM=1
export DRONE_QA_COUNT="${DRONE_QA_COUNT:-18001}"
unset DRONE_QA_PAIR DRONE_QA_BASELINE DRONE_QA_PROTOCOL
mkdir -p work
out=$(mktemp -d work/drone-soak-XXXXXXXX)
echo "$out"
args=(--groups drone)
if [[ -n "${DRONE_QA_BUILD:-}" ]]; then
  args+=(--frontend "$DRONE_QA_BUILD")
fi
status=0
modes=(replay ws)
if [[ -n "${DRONE_QA_CHANNEL:-}" ]]; then
  [[ "$DRONE_QA_CHANNEL" =~ ^(plain|xor|compact)$ ]] || exit 2
  modes=(udp ws)
  export DRONE_QA_LOSS=0.01
fi
for mode in "${modes[@]}"; do
  if [[ "$mode" != replay ]]; then export DRONE_QA_PROTOCOL="$mode"; fi
  echo "Starting $mode"
  .venv-web/bin/python -u tools/run_next_e2e.py "${args[@]}" 2>&1 | tee "$out/$mode.log" || status=1
  qa=$(sed -n 's/^drone \(.*\/drone-qa-[a-zA-Z0-9_-]*\)$/\1/p' "$out/$mode.log" | tail -1)
  if [[ -n "$qa" && -f "$qa/cadence.json" ]]; then
    cp "$qa/cadence.json" "$out/$mode.json"
    if [[ -f "$qa/render.json" ]]; then
      cp "$qa/render.json" "$out/$mode-render.json"
    fi
    if [[ -f "$qa/timeline.json" ]]; then
      cp "$qa/timeline.json" "$out/$mode-timeline.json"
    fi
  else
    echo "Missing timing evidence for $mode" >&2
    status=1
  fi
done
.venv-web/bin/python -m tools.drone_soak_report "$out" || status=1
exit "$status"
