#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p work/v42
export DRONE_V42_PNG=1
export DRONE_V41_PACK_WS="${DRONE_V41_PACK_WS:-0}"
unset DRONE_QA_LOAD DRONE_QA_CHANNEL
log=$(mktemp work/v42/soak-XXXXXXXX.log)
echo "$log"
status=0
bash tools/run_v41.sh long 2>&1 | tee "$log" || status=1
out=$(head -1 "$log")
if [[ -f "$out/udp.json" && -f "$out/ws.json" ]]; then
    .venv-web/bin/python -m tools.report_v41 "${1:-work/drone-v41-SRehxJK3}" "$out" "$out" --output "$out/comparison.json" || status=1
else
    echo 'Missing browser evidence' >&2
    status=1
fi
exit "$status"
