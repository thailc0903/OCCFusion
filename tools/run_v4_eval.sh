#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/.cache/toolchains/node/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NEXT_TELEMETRY_DISABLED=1
export PYTHONPATH="$PWD/.cache/drone-python:${PYTHONPATH:-}"
py="${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}"
mkdir -p work/v4
case "${1:-help}" in
  health)
    "$py" -m tools.corruption.health_v4
    "$py" -m tools.corruption.temporal_v4 ;;
  train)
    "$py" -m tools.drone_stream.distill_v4
    "$py" -m tools.drone_stream.check_v4 ;;
  dynamic|udp|ws)
    export DRONE_V4_CHROMA=1 DRONE_KEEP_WARM=1 DRONE_V4_GUARD=1
    DRONE_V4_GAMMA=$("$py" -c "import json; print(json.dumps(json.load(open('work/v4/adapter.json'))['gamma']))")
    export DRONE_V4_GAMMA
    if [[ "$1" == dynamic ]]; then
      DRONE_V4_ROLL=1 DRONE_V4_FLOW=1 bash tools/run_drone_v3.sh demo --dynamic-scene scene-0103 --frames 198 --loss 0 --single-pass --preload --root work/v4/moving
    else
      test -s work/v4/oem.json
      unset DRONE_QA_CHANNEL DRONE_QA_PAIR DRONE_QA_BASELINE DRONE_V4_FEC
      if [[ "$1" == udp ]]; then export DRONE_V4_FEC=1; fi
      export DRONE_V4_IPC=1 DRONE_V4_REVIEW=1 DRONE_QA_PROTOCOL="$1"
      export DRONE_QA_COUNT="${DRONE_QA_COUNT:-301}" DRONE_QA_STRICT=1 DRONE_QA_LIVE=1 DRONE_QA_SINGLE=1 DRONE_QA_LOSS=0
      args=(--groups drone)
      if [[ -n "${DRONE_QA_BUILD:-}" ]]; then args+=(--frontend "$DRONE_QA_BUILD"); fi
      .venv-web/bin/python -u tools/run_next_e2e.py "${args[@]}"
    fi ;;
  flow) bash tools/run_v4_flow.sh ;;
  video)
    for n in 6 16; do
      "$py" -m tools.video_offline.metric_v4 --max-frames "$n" --out-dir "work/v4/video$n"
    done ;;
  review)
    "$py" -m tools.urban_lab.risk_v4
    "$py" -m tools.urban_lab.oem_v4 ;;
  test)
    "$py" -m pytest -q tests/test_pipeline_v4.py tests/test_drone_soak.py tests/test_drone_network.py tests/test_drone_latency.py tests/test_urban_lab.py tests/test_urban_stream_upgrade.py tests/test_drone_v3.py tests/test_drone_v31.py tests/test_fusion_stress.py
    .venv-web/bin/python -m pytest -q web/backend/tests/test_drone.py web/backend/tests/test_urban_lab.py ;;
  *) echo 'Usage: bash tools/run_v4_eval.sh {test|health|train|dynamic|flow|video|review|udp|ws}' >&2; exit 2 ;;
esac
