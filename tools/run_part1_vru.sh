#!/usr/bin/env bash
# Run from the repository root in WSL. Never replace the existing VRU checkpoint.
set -euo pipefail
py="${RAV25_PYTHON:-$HOME/.venvs/rav25/bin/python}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 URBAN_RADAR_SHRINK=0
src=work/lab-next4
out=work/lab-next5
mkdir -p "$out" work/inference-worker
test -s "$src/trainval_part01.json"
test -s "$src/vru.pt"
test -s data/downloads/surroundocc/train.zip
"$py" -m pytest -q tests/test_part1_vru.py tests/test_vru_eval.py tests/test_urban_stream_upgrade.py
if [[ ! -s "$out/train/features/training.json" ]]; then
  "$py" -u -m tools.urban_lab.rare_train --part 1 --root "$out/train"
fi
exec 9>work/inference-worker/gpu.lock
flock 9
opts=(--paced --forecast --cuda-graph --robust-radar --consensus --free-bias .6 --dynamic-bias .35 --history 2 --mirror)
if [[ ! -s "$out/rare.pt" ]]; then
  "$py" -u -m tools.urban_lab.stream_model "${opts[@]}" --features "$src/features" \
    --rare "$out/train/features" --init "$src/vru.pt" --epochs 24 --transpose --dice-weight 1.3 \
    --checkpoint "$out/rare.pt" --out "$(mktemp -d "$out/fit-XXXXXX")/mini"
fi
run=$(mktemp -d "$out/eval-XXXXXX")
echo "Results: $run"
for model in before after; do
  ck="$src/vru.pt"
  if [[ "$model" == after ]]; then ck="$out/rare.pt"; fi
  "$py" -u -m tools.urban_lab.stream_model "${opts[@]}" --checkpoint "$ck" --out "$run/$model"
done
"$py" -m tools.urban_lab.paired_eval "$run/before" "$run/after" --output "$run/mini.json"
"$py" -u -m tools.urban_lab.trainval eval --partial --reference "$src/trainval_part01.json" \
  --before "$src/vru.pt" --after "$out/rare.pt" --out "$run/part01.json"
"$py" - "$run" <<'PY'
import sys,json
from pathlib import Path
root=Path(sys.argv[1])
for r in json.loads((root/'mini.json').read_bytes())['runs']:
    print(r['directory'], 'mini',r['semantic_miou'], 'response p95',r['response_ms_p95'],
          'missed',r['missed'], 'EPE',r['flow']['pooled_dynamic_epe_mps'])
pair=json.loads((root/'part01.json').read_bytes())
a,b=[pair['pooled'][key] for key in ('before','after')]
print('Part 1',pair['evaluated'],'frames',len(pair['by_scene']),'scenes')
for key in ['occupancy_iou','semantic_miou']:
    print(key,round(a[key]*100,4),'->',round(b[key]*100,4))
print('class                   before%  after%    delta   FP old/new      FN old/new')
for x,y in zip(a['per_class_semantic'],b['per_class_semantic']):
    print(f"{x['name']:22} {100*x['iou']:8.4f} {100*y['iou']:8.4f} {100*(y['iou']-x['iou']):+8.4f}",
          *(f"{x[k]-x['intersection']}/{y[k]-y['intersection']}" for k in ('prediction_count','gt_count')))
PY
