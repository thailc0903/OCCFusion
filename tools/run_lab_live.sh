#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
mkdir -p work/inference-worker
py="${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}"
flags=()
if [[ "${URBAN_ROBUST_RADAR:-1}" == 1 ]]; then flags+=(--robust-radar); fi
if [[ "${URBAN_CONSENSUS:-1}" == 1 ]]; then flags+=(--consensus); fi
if [[ "${URBAN_CUDA_GRAPH:-1}" == 1 ]]; then flags+=(--cuda-graph); fi
exec flock -w 14400 work/inference-worker/gpu.lock "$py" -u -m tools.urban_lab.live \
  --checkpoint "${URBAN_CHECKPOINT:-work/lab-next2/rot.pt}" --free-bias "${URBAN_FREE_BIAS:-0.6}" \
  --dynamic-bias "${URBAN_DYNAMIC_BIAS:-0.35}" \
  --cycles "${URBAN_CYCLES:-10}" "${flags[@]}" "$@"
