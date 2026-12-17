"""Offline-only evaluation of frozen motion, occupancy, calibration and corridor evidence."""
import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from tools.calibration.conformal_uq import compute_calibration_metrics
from tools.forecasting.flow_gt import AnnotationFlowIndex, DYNAMIC_CLASS_IDS
from tools.train_temporal_4d import VerifiedAssetLoader, load_offline_window_targets
from tools.verification.physics_guard import kinematic_feasibility_check
from .experiment import DATA, GT, SPLITS, sensors
from .algorithms import conservative_alerts


def corridor_counts(predicted, gt, ego, seconds, confirmed=None, offset=0., score=None, evidence=None):
    """Quantify obstacle overlap inside a nominal oriented footprint on known voxels only."""
    x, y = np.meshgrid(np.arange(200)*.5-49.75, np.arange(200)*.5-49.75, indexing='ij')
    angle = np.arctan2(ego[1], ego[0]) if np.hypot(*ego) >= .3 else np.pi/2
    x -= ego[0]*seconds
    y -= ego[1]*seconds
    area = (np.abs(x*np.cos(angle)+y*np.sin(angle)) <= 2.35) & (np.abs(y*np.cos(angle)-x*np.sin(angle)-offset) <= 1.05)
    p = predicted[area, 4:14]
    g = gt[area, 4:14]
    mask = g != 255
    obstacles = [1, *DYNAMIC_CLASS_IDS, 8, 15, 16]
    raw = np.isin(p, obstacles) & mask
    truth = (np.isin(g, obstacles) & mask).any()
    def event(value):
        if not mask.any():
            return None
        return ('t' if value == truth else 'f') + ('p' if value else 'n')
    priority = raw & confirmed[area,None] if confirmed is not None else raw
    if evidence is not None:
        priority = priority | (evidence[area,4:14] & mask)
    return dict(event=event(raw.any()), priority_event=event(priority.any()),
                max_support=int(score[area][raw.any(axis=1)].max(initial=0)) if score is not None else None,
                valid_voxels=int(mask.sum()), footprint_voxels=int(mask.size))


def counts_for(rows, field):
    result = {k:sum(e[field]==k for e in rows) for k in ('tp','fp','fn','tn',None)}
    result['unobserved'] = result.pop(None)
    return result


def audit(folder):
    report = json.loads((folder / 'report.json').read_bytes())
    if report['downstream_allowed'] or not report['analysis_only_no_vehicle_control']:
        raise ValueError('Expected an analysis-only report')
    manifest = json.loads((SPLITS/'validation_manifest.json').read_bytes())
    windows = {w['anchor_token']:w for w in manifest['windows'] if w['status'] == 'ready'}
    rows = report['windows']
    if len(rows) != len(windows) or {w['anchor_sample_token'] for w in rows} != set(windows):
        raise ValueError('Incomplete validation split')
    tables = sensors._load_nuscenes_sensor_tables(DATA)
    loader = VerifiedAssetLoader(AnnotationFlowIndex(DATA))
    events, prob, correct, shifted = [], [], [], []
    candidates = {'original': [], 'shifted': []}
    for row in rows:
        token = row['anchor_sample_token']
        window = windows[token]
        raw = (folder/(token+'.npz')).read_bytes()
        if hashlib.sha256(raw).hexdigest() != row['artifact_sha256']:
            raise ValueError('Unverified forecast')
        with np.load(BytesIO(raw), allow_pickle=False) as data:
            forecast, velocity = data['forecast'], data['flow_mps'].astype('f')
            confirmed = data['confirmed'] if 'confirmed' in data else None
            candidate = conservative_alerts(forecast,data['support']) if 'support' in data else None
            if 'retained' in data and not np.array_equal(candidate,data['retained']):
                raise ValueError('Inconsistent retained evidence')
        labels, confidence, _ = loader.load_cached_frame(window['history'][-1])
        gt = sensors._load_anchor_gt(tables, token, GT)
        valid = gt != 255
        prob.append(confidence[valid][::8])
        correct.append((labels[valid][::8] == gt[valid][::8]).astype(float))
        targets, _, _ = load_offline_window_targets(window, loader)
        ego = sensors._estimate_ego_velocity_xy(window, loader.flow_index)
        for h, target in enumerate(targets):
            t = .5 * (h+1)
            priority = confirmed[h] if confirmed is not None else None
            counts = corridor_counts(forecast[h], target.labels, ego, t, priority)
            if candidate is not None:
                for offset in (0.,-7.,-3.5,3.5,7.):
                    candidates['shifted' if offset else 'original'].append(
                        corridor_counts(forecast[h],target.labels,ego,t,candidate[h],offset))
            # Fixed offsets in both directions, including adjacent lanes and kerbs.
            for offset in (-7.,-3.5,3.5,7.):
                shifted.append(dict(token=token,horizon_s=t,offset_m=offset,
                                    **corridor_counts(forecast[h],target.labels,ego,t,priority,offset)))
            checks = kinematic_feasibility_check(forecast[h], velocity[h])
            events.append(dict(token=token, horizon_s=t, **counts,
                               static_violations=checks['static_flow_violation_voxels'],
                               speed_violations=checks['speed_limit_violation_voxels']))
    p = np.clip(np.concatenate(prob).astype(float), 1/17+1e-4, .9999)
    correct = np.concatenate(correct)
    temperature = report['calibration']['temperature']['fitted_temperature']
    calibrated = 1/(1+16*((1-p)/(16*p))**(1/temperature))
    totals = counts_for(events,'event')
    return dict(scope='known voxel overlap in constant velocity footprint, not collision labels',
                counts=totals, events=events,
                conservative={key:counts_for(rows,'priority_event') for key,rows in candidates.items() if rows},
                priority_counts=counts_for(events,'priority_event'),
                shifted=dict(counts=counts_for(shifted,'event'),events=shifted,
                             priority_counts=counts_for(shifted,'priority_event')),
                static_violations=sum(e['static_violations'] for e in events),
                speed_violations=sum(e['speed_violations'] for e in events),
                before=compute_calibration_metrics(p, correct),
                after=compute_calibration_metrics(calibrated, correct))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('lab', type=Path)
    args = parser.parse_args()
    result = audit(args.lab)
    (args.lab/'audit.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(result['counts'], result['before']['ece'], result['after']['ece'])
