#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/.cache/drone-python:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export URBAN_SLOW_FILL=1 URBAN_EXTENDED=1 URBAN_WEIGHTED_RADAR=1 URBAN_RADAR_SIGMA=1.9
if [[ "${1:-}" == socket-eval ]]; then
  shift
  exec "${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}" -m tools.drone_stream.socket_eval "$@"
fi
exec "${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}" -m tools.drone_stream "$@"
