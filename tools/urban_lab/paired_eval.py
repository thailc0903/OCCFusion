"""Pair CUDA replay artifacts by sample identity and recompute semantic metrics from GT."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tools import evaluate_occupancy as occ
from .stream_features import frames, GT, DATA, sensors, earlier_lidar


def compare(directories):
    expected = frames()['validation']
    runs = []
    tables = sensors._load_nuscenes_sensor_tables(DATA)
    for directory in directories:
        payload = (directory/'stream.json').read_bytes()
        report = json.loads(payload)
        labels = np.load(directory/'stream-labels.npy',mmap_mode='r',allow_pickle=False)
        if (labels.shape != (len(expected),200,200,16) or labels.dtype!=np.uint8
                or len(report['frames']) != len(expected) or report['downstream_allowed']
                or not report['analysis_only_no_vehicle_control']):
            raise ValueError(f'Invalid replay at {directory}')
        runs.append((report,labels,hashlib.sha256(payload).hexdigest()))
    reference = runs[0][0]
    results = []
    totals = np.zeros((len(runs),17,17),dtype=np.int64)
    for i,row in enumerate(expected):
        target = sensors._load_anchor_gt(tables,row['token'],GT)
        for j,(run,labels,_) in enumerate(runs):
            item = run['frames'][i]
            expected_ages = {k:v for k,v in reference['frames'][i]['ages_us'].items()
                             if not k.startswith('LIDAR_PREV_')}
            if run.get('history',0):
                lidar = tables['_sd_by_sample'][row['token']]['LIDAR_TOP']
                for key,sd in earlier_lidar(lidar,tables['sample_data'],run['history']):
                    expected_ages[key] = lidar['timestamp']-sd['timestamp']
            if (any(item[k]!=v for k,v in row.items()) or item['ages_us']!=expected_ages
                    or any(not 0<=age<=150000 for age in item['ages_us'].values())):
                raise ValueError(f'Unmatched sensor inputs at frame {i}')
            totals[j] += occ.confusion_statistics(labels[i],target)
    for j,(run,grid,digest) in enumerate(runs):
        quality = occ.summarize(totals[j])
        if quality!=run['metrics']['all']:
            raise ValueError('Mismatched confusion matrix')
        future = run['future']
        if (future['tokens']!=reference['future']['tokens'] or len(set(future['tokens']))!=26
                or any(occ.summarize(m['confusion_matrix'])!=m for m in future['occupancy'])):
            raise ValueError('Unmatched forecast')
        schedule = run['schedule']
        latencies = np.array([r['response_ms'] for r in run['frames']])
        if (schedule['hz']!=10 or not np.isfinite(latencies).all()
                or schedule['missed']!=int((latencies>100).sum())):
            raise ValueError('Inconsistent deadline accounting')
        result = dict(directory=str(directories[j]),report_sha256=digest,checkpoint=run['sha256'],
                      history=run.get('history',0),mirror=run.get('mirror',False),
                      radar_shrink=run.get('radar_shrink',False),vru=run.get('vru',False),
                      free_bias=run.get('free_bias',0.),cuda_graph=run.get('cuda_graph',False),
                      robust_radar=run.get('robust_radar',False),dice_weight=run.get('dice_weight',0.),
                      consensus=run.get('consensus',False),bridge=run.get('bridge',False),
                      dynamic_bias=run.get('dynamic_bias',0.),
                      occupancy_iou=quality['occupancy_iou'],semantic_miou=quality['semantic_miou'],
                      class_iou={c['name']:c['iou'] for c in quality['per_class_semantic']},
                      response_ms_p95=float(np.percentile(latencies,95)),missed=schedule['missed'],
                      future_miou=[m['semantic_miou'] for m in future['occupancy']],
                      flow={k:v for k,v in future['flow'].items() if k.endswith(('_m','_mps','track_count'))})
        results.append(result)
    return dict(frames=len(expected),windows=26,analysis_only=True,runs=results)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folders',nargs='+',type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(compare(args.folders),indent=2,allow_nan=False))
