#!/usr/bin/env bash
# Rebuild the CPU lab from verified caches. An optional local video replaces CAM_FRONT.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if (( $# > 1 )); then echo 'Usage: bash tools/run_urban_lab.sh [video]' >&2; exit 2; fi
py="${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}"
device="${URBAN_DEVICE:-cpu}"
stress="${URBAN_STRESS:-work/stress_test/fusion_robustness_v1/robustness_report.json}"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset OPENAI_API_KEY
mkdir -p work
out="$(mktemp -d "$PWD/work/urban-lab-XXXXXX")"
echo "Lab output: $out"
video=()
if (( $# )); then
  if [[ ! -f "$1" ]]; then echo 'Expected a local video file' >&2; exit 2; fi
  video=(--video "$1")
  "$py" -m tools.urban_lab.video --mode online "${video[@]}" --out "$out/video-online"
fi
"$py" -m tools.urban_lab.video --mode offline "${video[@]}" --out "$out/video-offline"
"$py" -m tools.urban_lab.preview --out "$out/preview"
"$py" -u -m tools.urban_lab.experiment --device "$device" --wait-gpu --out "$out/urban"
"$py" -m tools.urban_lab.audit "$out/urban"
"$py" -m tools.mining.hard_case_miner --no-vlm --safety-report "$out/urban/report.json" \
  --out-dir "$out/urban-mining" --top-k 5
extra=()
if [[ -n ${URBAN_STREAM:-} ]]; then extra+=(--stream "$URBAN_STREAM"); fi
if [[ ${URBAN_PUBLISH:-0} == 1 ]]; then extra+=(--publish "${VIEWER_URBAN_LAB_ROOT:-$PWD/work/urban_lab}"); fi
"$py" -m tools.urban_lab.view --lab "$out/urban" --preview "$out/preview" \
  --video "$out/video-offline" --stress "$stress" --out "$out/review.html" "${extra[@]}"
echo "Review: $out/review.html"
