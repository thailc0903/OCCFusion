"""Evaluate fixed sensor-only fusion on a scene-disjoint holdout."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from tools.evaluate_occupancy import confusion_statistics, summarize
from tools.benchmark_fusion_robustness import SCENARIO_HEALTH_WEIGHTS
from .adverse_weather import spatial_sensor_health_ensemble
from .health_replay import CONFIGS, read_inputs
from .health_v33 import scores, classify, load_selection, fuse_cuda


def partition(frames, development):
    scenes = {r[0] for r in development}
    tokens = {r[2] for r in development}
    if not scenes or len(scenes)!=len(development) or len(tokens)!=len(development):
        raise ValueError('Invalid development selection')
    result = []
    for scene,_,token,_ in frames:
        if token in tokens and scene not in scenes:
            raise ValueError('Inconsistent development token')
        result.append('development' if scene in scenes else 'holdout')
    return result


def compare(matrices, indices):
    summary = {key:summarize(sum(rows[i] for i in indices)) for key,rows in matrices.items()}
    def delta(ids):
        return float(100*(summarize(sum(matrices['v33'][i] for i in ids))['semantic_miou']-
                          summarize(sum(matrices['frozen'][i] for i in ids))['semantic_miou']))
    leave = [delta([i for i in indices if i!=j]) for j in indices] if len(indices)>1 else []
    return dict(metrics=summary,delta_pp=delta(indices),wins=sum(delta([i])>0 for i in indices),
                leave_one_out_delta_pp=leave)


def run(root,model_path,development_only=False,cuda=False):
    sel,report = load_selection(root)
    model = json.loads(model_path.read_bytes())
    if model['base_sha256']!=sel['sha256']:
        raise ValueError('Changed base fusion')
    frames = sel['frames']
    split = partition(frames,model['development'])
    if not development_only and 'holdout' not in split:
        raise ValueError('Independent scenes required')
    if development_only and 'holdout' in split:
        raise ValueError('Development run cannot read holdout scenes')
    groups = {k:[i for i,v in enumerate(split) if v==k] for k in sorted(set(split))}
    result = dict(model=model,model_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),
                  frames=frames,groups=groups,scenarios={},analysis_only_no_vehicle_control=True,
                  downstream_allowed=False)
    cache = root/'inputs'
    for scenario in report['scenarios']:
        stats = {k:[] for k in ['frozen','v31','v33']}
        elapsed = []
        cuda_ms = []
        for i,(_,_,token,_) in enumerate(frames):
            inputs = read_inputs(cache,scenario,i,token)
            pred = {name:(p['labels'],p['probability']) for name,p in zip(CONFIGS,inputs)}
            frozen = spatial_sensor_health_ensemble(pred,health_weights=SCENARIO_HEALTH_WEIGHTS[scenario])[0]
            start = perf_counter()
            z = scores([p['logits'] for p in inputs],[p['quality'] for p in inputs])
            current = classify(z,model['bias'])
            elapsed.append((perf_counter()-start)*1000)
            if cuda:
                start = perf_counter()
                gpu = fuse_cuda([p['logits'] for p in inputs],[p['quality'] for p in inputs],model['bias'])
                cuda_ms.append((perf_counter()-start)*1000)
                if not np.array_equal(current,gpu):
                    raise ValueError(f'CUDA mismatch at {scenario}/{token}')
            truth = np.load(cache/f'gt-{i}.npy')
            for key,labels in [('frozen',frozen),('v31',z.argmax(-1)),('v33',current)]:
                stats[key].append(confusion_statistics(labels,truth))
        original = {r['config']:r for r in report['results'] if r['scenario']==scenario}
        for key,value in [('frozen',original['ADAPTIVE_ENSEMBLE']['frozen_miou_pct']),
                          ('v31',original['SENSOR_HEALTH_V31']['miou_pct'])]:
            if round(100*summarize(sum(stats[key]))['semantic_miou'],2)!=value:
                raise ValueError('Control mismatch with GPU report')
        row = {key:compare(stats,ids) for key,ids in groups.items()}
        row['all'] = compare(stats,list(range(len(frames))))
        row['fusion_ms'] = elapsed
        row['fusion_cuda_with_copy_ms'] = cuda_ms
        result['scenarios'][scenario] = row
        print(scenario,{k:round(row[k]['delta_pp'],4) for k in groups},flush=True)
    (root/'comparison-v33.json').write_text(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--model',type=Path,default=Path(__file__).with_name('health_v33.json'))
    p.add_argument('--development-only',action='store_true')
    p.add_argument('--cuda',action='store_true')
    args = p.parse_args()
    run(args.root,args.model,args.development_only,args.cuda)
