"""Recompute all paired metrics and leave-one-scene-out sensitivity from immutable model outputs."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.benchmark_fusion_robustness import SCENARIO_HEALTH_WEIGHTS
from tools.corruption.adverse_weather import spatial_sensor_health_ensemble
from tools.corruption.health_replay import CONFIGS, fuse, read_inputs
from tools.evaluate_occupancy import confusion_statistics, summarize


def validate_selection(selection,report,digest):
    from nuscenes.utils.splits import val, mini_train, mini_val
    frames = selection['frames']
    allowed = set(val)-set(mini_train)-set(mini_val)
    if (not frames or selection['split']!='trainval_nonmini' or report['split']!=selection['split']
            or digest!=selection['sha256'] or not {r[0] for r in frames}<=allowed
            or len({r[0] for r in frames})!=len(frames) or len({r[2] for r in frames})!=len(frames)
            or [tuple(r[:3]) for r in frames]!=[(f['scene'],f['frame_index'],f['sample_token'])
                                                for f in report['evaluated_frames']]):
        raise ValueError('Inconsistent holdout, non-independent selection or changed ensemble')


def verify(folder):
    selection = json.loads((folder/'selection.json').read_text())
    report = json.loads((folder/'robustness_report.json').read_text())
    digest = hashlib.sha256(Path(__file__).with_name('health_replay.py').read_bytes()).hexdigest()
    validate_selection(selection,report,digest)
    cache = folder/'inputs'
    result = dict(selection=selection,scenarios={},analysis_only_no_vehicle_control=True,
                  downstream_allowed=False)
    for scenario in report['scenarios']:
        matrices = {name:[] for name in ('frozen','v3','v31')}
        for i,(_,_,token,_) in enumerate(selection['frames']):
            packets = read_inputs(cache,scenario,i,token)
            pred = {k:(v['labels'],v['probability']) for k,v in zip(CONFIGS,packets)}
            quality = [v['quality'] for v in packets]
            v31 = fuse([v['logits'] for v in packets],quality)
            v3 = spatial_sensor_health_ensemble(pred,health_weights=dict(zip(CONFIGS,quality)))[0]
            frozen = spatial_sensor_health_ensemble(pred,health_weights=SCENARIO_HEALTH_WEIGHTS[scenario])[0]
            truth = np.load(cache/f'gt-{i}.npy')
            for name,labels in [('frozen',frozen),('v3',v3),('v31',v31)]:
                matrices[name].append(confusion_statistics(labels,truth))
        stats = {k:summarize(sum(v)) for k,v in matrices.items()}
        rows = {r['config']:r for r in report['results'] if r['scenario']==scenario}
        scores = {k:round(100*v['semantic_miou'],2) for k,v in stats.items()}
        if scores!={'frozen':rows['ADAPTIVE_ENSEMBLE']['frozen_miou_pct'],
                    'v3':rows['ADAPTIVE_ENSEMBLE']['miou_pct'],'v31':rows['SENSOR_HEALTH_V31']['miou_pct']}:
            raise ValueError('Cached metrics disagree with GPU run')
        scene_delta = {}
        leave_out = {}
        for i,(name,*_) in enumerate(selection['frames']):
            for target,omit in ((scene_delta,False),(leave_out,True)):
                def score(k):
                    parts = matrices[k]
                    return summarize(sum(parts)-parts[i] if omit else parts[i])['semantic_miou']
                target[name] = 100*(score('v31')-score('frozen'))
        result['scenarios'][scenario] = dict(metrics=stats,scene_delta_pp=scene_delta,
                                             leave_one_out_delta_pp=leave_out)
        print(scenario,scores, 'wins',sum(d>0 for d in scene_delta.values()),flush=True)
    (folder/'verified.json').write_text(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    verify(p.parse_args().folder)
