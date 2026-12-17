#!/usr/bin/env bash
# WSL. Use a separate run directory, isolate expensive GPU work, and audit frozen outputs.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
mkdir -p work/inference-worker
out="$(mktemp -d "$PWD/work/stream-eval-XXXXXX")"
py="${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
echo "Output: $out"
"$py" -u -m tools.urban_lab.stream_features --out "$out/features"
(
  flock -w 14400 9
  "$py" -u -m tools.urban_lab.stream_model --features "$out/features" --epochs 24 --checkpoint "$out/stream.pt" --out "$out/stream"
  "$py" -u -m tools.urban_lab.stream_model --checkpoint "$out/stream.pt" --out "$out/stream-paced" --paced
  "$py" -u -m tools.urban_lab.stream_model --features "$out/features" --epochs 96 --checkpoint "$out/long.pt" --out "$out/stream4d" --paced --forecast
  for mode in reference optimized exact; do
    folder="$out/online-$mode"
    if [[ "$mode" == optimized ]]; then folder="$out/online"; args=(); else args=("--$mode"); fi
    "$py" -u tools/online_stream/fast_occfusion_runtime.py --frames 6 --fp16 --save-labels "${args[@]}" --out-dir "$folder"
  done
) 9>work/inference-worker/gpu.lock
RAV25_STREAM_OUTPUT="$out" "$py" -m pytest -q evals/stream --junitxml="$out/stream-eval.xml"
echo "Report: $out/stream4d/stream.json"
