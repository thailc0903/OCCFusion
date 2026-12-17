#!/usr/bin/env bash
# Train with verified OCCFusion pseudo-labels and measure on identical packets.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py="${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}"
old="${STREAM_BASE:-work/after-R9XmRA}"
mkdir -p work/inference-worker
out="$(mktemp -d "$PWD/work/student-XXXXXX")"
echo "Student output: $out"
exec 9>work/inference-worker/gpu.lock
flock -w 14400 9
model=("$py" -u -m tools.urban_lab.stream_model --paced --forecast)
"${model[@]}" --checkpoint "$old/long.pt" --out "$out/baseline"
"${model[@]}" --features "${STREAM_FEATURES:-$old/features2}" --init "$old/long.pt" \
  --teacher work/forecasting/training_readiness_after_cache_v1/train_manifest.json \
  --epochs 48 --checkpoint "$out/student.pt" --out "$out/student"
for mode in tuned graph; do
  flags=()
  if [[ $mode == graph ]]; then flags+=(--cuda-graph); fi
  "${model[@]}" --checkpoint "$out/student.pt" --free-bias .45 "${flags[@]}" --out "$out/$mode"
done
cmp "$out/tuned/stream-labels.npy" "$out/graph/stream-labels.npy"
"${model[@]}" --checkpoint "$out/student.pt" --free-bias .45 --cuda-graph --robust-radar --out "$out/robust"
"${model[@]}" --features "${STREAM_FEATURES:-$old/features2}" --init "$out/student.pt" \
  --teacher work/forecasting/training_readiness_after_cache_v1/train_manifest.json \
  --epochs 48 --dice-weight 1 --checkpoint "$out/dice.pt" --out "$out/dice" \
  --free-bias .45 --cuda-graph --robust-radar
"${model[@]}" --features "${STREAM_FEATURES:-$old/features2}" --init "$out/dice.pt" \
  --teacher work/forecasting/training_readiness_after_cache_v1/train_manifest.json \
  --epochs 48 --transpose --dice-weight 1.3 --checkpoint "$out/rot.pt" --out "$out/chosen" \
  --free-bias .6 --dynamic-bias .35 --cuda-graph --robust-radar --consensus
"$py" -m tools.urban_lab.paired_eval "$out"/{baseline,student,tuned,graph,robust,dice,chosen} --output "$out/paired.json"
echo "Graph and eager labels match. URBAN_CHECKPOINT=$out/rot.pt"
