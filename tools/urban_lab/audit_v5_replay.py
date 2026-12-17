"""Re-evaluate postprocessing on frozen labels, no GPU or retraining."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

from . import stream_flow as flow
from .experiment import DATA
from .stream_features import sensors, rasterize
from .student_report import alert_delta, read


def main(v8=False):
    folder = (Path(Path('work/lab-next12/latest').read_text().strip())/'v8' if v8
              else Path('work/lab-next10/eval-HmutN1/weighted'))
    run = read(folder/'stream.json')
    labels = np.load(folder/'stream-labels.npy',mmap_mode='r')
    tables = sensors._load_nuscenes_sensor_tables(DATA)
    cv2.setNumThreads(1)
    base = run['future']
    # Radar channels use current causal returns, independent of LiDAR history.
    inputs = {f['token']:(a,rasterize(tables,f['token'])[0])
              for f,a in zip(run['frames'],labels,strict=True) if f['token'] in base['tokens']}
    output = {}
    trials = ('reference','diagonal','gaussian_diagonal') if v8 else ('reference','canopy','canopy_motion')
    for name in trials:
        frozen = {}
        for token,(a,x) in inputs.items():
            adaptive = name!='gaussian_diagonal'
            velocity = flow.radar_velocity(x,True,True,weighted=True,adaptive=adaptive,motion_guard=adaptive,
                                           shrink=False,local=False)
            frozen[token] = flow.rollout(a,x,speed=velocity,propagate=v8 or name=='canopy_motion',
                                         diagonal=name.endswith('diagonal'))
        result = flow.evaluate(frozen,True,depth=True,guard=True,edge=True,foliage=v8 or name!='reference')
        delta = alert_delta(base['alerts'],result['alerts'])
        scores = {k:result['flow'][k] for k in ('pooled_dynamic_epe_mps','ADE_m','FDE_m')}
        if name=='reference' and (any(abs(v-base['flow'][k])>1e-8 for k,v in scores.items())
                or any(row['added'] or row['fixed'] for group in delta.values() for row in group.values())):
            raise ValueError('Frozen reference reproduction failed')
        output[name] = dict(scores=scores,alerts=delta)
        print(name,scores,delta['shifted_priority_event'],flush=True)
    (folder.parent/('offline_v8.json' if v8 else 'offline_postprocess.json')).write_text(json.dumps(output,indent=2,allow_nan=False))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--v8',action='store_true')
    main(parser.parse_args().v8)
