"""Fit a small motion gate, calibrate and compare three forecasting variants."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from tools import evaluate_occupancy as occ, run_phase2_safety_uq as sensors
from tools.calibration.conformal_uq import (HierarchicalConformalCalibrator, compute_uncertainty_maps,
                                            fit_temperature_scaling)
from tools.forecasting import evaluation
from tools.forecasting.flow_gt import AnnotationFlowIndex, FlowMetricsAccumulator
from tools.forecasting.kinematic_priors import SavedDetectionVelocityIndex
from tools.forecasting.temporal_model import Temporal4DOccFlowNet
from tools.mining.hard_case_miner import score_hard_case_window
from tools.risk.risk_field import compute_occlusion_shadow_map, evaluate_counterfactual_trajectories
from tools.train_temporal_4d import (VerifiedAssetLoader, gpu_lane_lock, load_causal_window_inputs,
                                     load_offline_window_targets)
from tools.verification.physics_guard import run_all_physics_checks
from .algorithms import (FlowGate, exact_set_size, oriented_exposure, evidence_score,
                         choose_threshold, conservative_alerts)
from .model import infer

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/nuscenes'
GT = DATA / 'occ_samples/nuscenes_occ/samples'
SPLITS = ROOT / 'work/forecasting/training_readiness_after_cache_v1'
RUN = ROOT / 'work/forecasting/temporal_4d_v2'
CAMERAS = ('CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT')


def verify(path, record):
    if path.stat().st_size != record['bytes'] or hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
        raise ValueError(f'Unverified asset {path}')


def partition(train, validation):
    scenes = sorted({w['scene'] for w in train})
    if len(scenes) < 6 or set(scenes) & {w['scene'] for w in validation} or not validation:
        raise ValueError('Need independent train, temperature, quantile and validation scenes')
    def choose(subset):
        samples = []
        for scene in subset:
            rows = [w for w in train if w['scene'] == scene]
            indices = np.linspace(0, len(rows)-1, min(3, len(rows)), dtype=int)
            samples.extend(rows[i] for i in indices)
        return samples
    return dict(gate=choose(scenes[:-4]), temperature=choose(scenes[-4:-2]),
                quantile=choose(scenes[-2:]), validation=validation)


def load_assets(device):
    report = json.loads((RUN / 'temporal_4d_report.json').read_bytes())
    data = []
    for split in ('train', 'validation'):
        path = SPLITS / (split + '_manifest.json')
        verify(path, report['provenance'][split + '_manifest'])
        manifest = json.loads(path.read_bytes())
        if manifest['protocol_fingerprint'] != report['protocol_fingerprint']:
            raise ValueError('Protocol mismatch')
        data.append([w for w in manifest['windows'] if w['status'] == 'ready'])
    checkpoint = RUN / 'checkpoint_temporal_4d.pt'
    record = report['model']['checkpoint_record']
    verify(checkpoint, record)
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if payload['protocol_fingerprint'] != report['protocol_fingerprint']:
        raise ValueError('Checkpoint protocol mismatch')
    model = Temporal4DOccFlowNet(bev_dim=payload['bev_dim']).eval()
    model.load_state_dict(payload['state_dict'], strict=True)
    return model.to(device), partition(*data), record


def calibrate(parts, loader, tables):
    def sample(windows):
        rows = []
        for window in windows:
            labels, prob, _ = loader.load_cached_frame(window['history'][-1])
            gt = sensors._load_anchor_gt(tables, window['anchor_token'], GT)
            if gt is None:
                raise ValueError('Missing calibration GT')
            mask = gt != 255
            rows.append(tuple(x[mask][::8] for x in (labels, prob, gt)))
        return [np.concatenate(arrays) for arrays in zip(*rows)]
    labels, prob, gt = sample(parts['temperature'])
    temp = fit_temperature_scaling(prob, (labels == gt).astype('f'), num_classes=17)
    # Calibrate more conservatively on the same disjoint training scenes.
    # Keep the previous 90% fit for a paired comparison of set size and coverage.
    data = sample(parts['quantile'])
    baseline = HierarchicalConformalCalibrator(alpha=.1, temperature=temp['fitted_temperature'])
    calibrator = HierarchicalConformalCalibrator(alpha=.05, temperature=temp['fitted_temperature'])
    return calibrator, baseline, dict(temperature=temp, conformal=calibrator.fit(*data),
                                      baseline=baseline.fit(*data))


def fit_gate(windows, loader, detector, model, device, tables):
    from .audit import corridor_counts
    gate = FlowGate()
    examples = []
    for i, window in enumerate(windows):
        prior = load_causal_window_inputs(window, loader, detector)
        (_, base), (labels, learned), _ = infer(model, prior, device)
        points,_,_ = sensors._load_lidar_and_cams(tables,window['anchor_token'],DATA,cam_names=())
        score = evidence_score(labels, points)
        ego = sensors._estimate_ego_velocity_xy(window,loader.flow_index)
        future, targets, _ = load_offline_window_targets(window, loader)
        for h, target in enumerate(targets):
            for offset in (-7.,-3.5,0.,3.5,7.):
                result = corridor_counts(labels[h],future[h].labels,ego,.5*(h+1),offset=offset,score=score[h])
                if result['event']:
                    examples.append((result['max_support'], result['event'] in ('tp','fn')))
            m = target.dynamic_valid
            gate.observe(base[h][m], learned[h][m], target.flow_mps[m])
        print('fit', i+1, window['scene'], flush=True)
    return gate,choose_threshold(examples)


def verify_prediction(prior, window, forecasts, flow, calibrator, tables, loader, detector, threshold):
    token = window['anchor_token']
    labels, prob = prior.aligned_labels[-1], prior.aligned_prob[-1]
    points, cameras, matrices = sensors._load_lidar_and_cams(tables, token, DATA, cam_names=CAMERAS)
    boxes, names = sensors._load_detection_boxes(detector, token)
    # Anchor checks use anchor motion, never the first future field.
    velocity = np.zeros((*labels.shape, 3), dtype='f')
    velocity[..., :2] = np.moveaxis(prior.fused_flow_bev, 0, -1)[:, :, None, :]
    from tools.forecasting.flow_gt import DYNAMIC_CLASS_IDS
    velocity[~np.isin(labels, DYNAMIC_CLASS_IDS)] = 0
    checks = run_all_physics_checks(labels, velocity, points, boxes, names, cameras, matrices)
    ray = checks.pop('_ray_violation_bev_mask')
    if ray is None:
        raise ValueError('Missing ray evidence')
    sets = exact_set_size(labels, prob, calibrator)
    uq = compute_uncertainty_maps(labels, prob, prior.aligned_labels[1], prior.aligned_valid[1],
                                  temperature=calibrator.temperature)
    uq = {k: v for k, v in uq.items() if not k.startswith('_')}
    shadow = compute_occlusion_shadow_map(labels)
    shadow_map = shadow.pop('_shadow_risk_bev')
    ego = sensors._estimate_ego_velocity_xy(window, loader.flow_index)
    uncertain = (sets[:, :, 4:14] != 1).any(axis=2)
    risk = evaluate_counterfactual_trajectories(forecasts, ego, shadow_risk_bev=shadow_map)
    scores = evidence_score(forecasts, points)
    confirmed = scores >= threshold
    exposure, footprint = oriented_exposure(forecasts, ego, shadow_map, uncertain, confirmed=confirmed)
    retained = conservative_alerts(forecasts, scores)
    cautious, _ = oriented_exposure(forecasts, ego, shadow_map, uncertain, confirmed=retained)
    for step, detail in zip(exposure['steps'], cautious['steps']):
        step['retained_hits'] = detail['alert_hits']
    item = dict(scene_name=window['scene'], anchor_frame_index=sensors.anchor_frame_index(window),
                anchor_sample_token=token, physics_guard=checks, uncertainty=uq,
                conformal_uq=dict(mean_conformal_set_size=float(sets.mean()),
                                  empty_voxels=int((sets == 0).sum())),
                occlusion_shadow=shadow, risk_field=risk, oriented_exposure=exposure,
                review_status='pending_engineer_review')
    item['hard_case_scoring'] = score_hard_case_window(item)
    maps = dict(anchor=labels, forecast=forecasts, flow_mps=flow.astype('float16'),
                ray_conflict=ray, uncertain=uncertain, shadow=shadow_map, footprint=footprint,
                confirmed=confirmed, retained=retained, support=scores)
    return item, maps


def run(out, device):
    model, parts, checkpoint = load_assets(device)
    tables = sensors._load_nuscenes_sensor_tables(DATA)
    loader = VerifiedAssetLoader(AnnotationFlowIndex(DATA))
    detector = SavedDetectionVelocityIndex(ROOT / 'work_dirs/benchmark_detection_mini_val')
    calibration, baseline, fit = calibrate(parts, loader, tables)
    baseline_sizes = []
    gate,priority = fit_gate(parts['gate'], loader, detector, model, device, tables)
    names = ['kinematic', 'temporal', 'hybrid']
    metrics = {name: FlowMetricsAccumulator() for name in names}
    counts = {name: np.zeros((3, 17, 17), dtype=np.int64) for name in names}
    items, timings, coverages = [], [], []
    for i, window in enumerate(parts['validation']):
        start = perf_counter()
        prior = load_causal_window_inputs(window, loader, detector)
        base, learned, ms = infer(model, prior, device)
        t = perf_counter()
        velocity = gate.predict(learned[0], base[1], learned[1])
        stop = perf_counter()
        item, maps = verify_prediction(prior, window, learned[0], velocity, calibration, tables, loader, detector,
                                       priority['threshold'])
        timings.append(dict(model_ms=ms, gate_ms=1000*(stop-t), cached_forecast_ms=1000*(stop-start),
                            checks_with_sensor_io_ms=1000*(perf_counter()-stop)))
        path = out / (window['anchor_token'] + '.npz')
        np.savez_compressed(path, **maps)
        item['artifact_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        items.append(item)
        baseline_sizes.append(float(exact_set_size(prior.aligned_labels[-1],prior.aligned_prob[-1],baseline).mean()))
        # Targets are read only after the prediction and the review evidence are frozen.
        gt = sensors._load_anchor_gt(tables, window['anchor_token'], GT)
        if gt is None:
            raise ValueError('Missing validation GT')
        covered = calibration.predict_sets_and_verify(prior.aligned_labels[-1], prior.aligned_prob[-1], gt)
        coverages.append({k:v for k,v in covered.items() if k.startswith('empirical_')})
        targets, flows, tracks = load_offline_window_targets(window, loader)
        for name, (labels, motion) in zip(names, (base, learned, (learned[0], velocity))):
            for h, target in enumerate(targets):
                counts[name][h] += evaluation.statistics(labels[h], target.labels, target.in_bounds, target.known)
            metrics[name].update(motion, flows, tracks, pred_occ_horizons=labels)
        print('validation', i+1, window['scene'], item['anchor_frame_index'], flush=True)
        del maps, covered, targets, flows, prior, base, learned, velocity

    result = {}
    for name in names:
        by_horizon = [occ.summarize(c) for c in counts[name]]
        result[name] = dict(flow=metrics[name].summarize(),
                            occupancy=[{k:v for k,v in r.items() if k in ('occupancy_iou', 'semantic_miou',
                                       'valid_voxel_count')} for r in by_horizon])
    report = dict(schema='urban_lab_v1', device=str(device), checkpoint=checkpoint,
                  analysis_only_no_vehicle_control=True, review_status='pending_engineer_review',
                  downstream_allowed=False, vlm_enabled=False, windows=items,
                  split={k:[dict(scene=w['scene'], token=w['anchor_token']) for w in v] for k,v in parts.items()},
                  set_sizes=dict(baseline=float(np.mean(baseline_sizes)),
                                 current=float(np.mean([i['conformal_uq']['mean_conformal_set_size'] for i in items]))),
                  priority_fit=priority, calibration=fit, coverage={k:float(np.mean([r[k] for r in coverages if r[k] is not None]))
                                            for k in coverages[0]},
                  gate=dict(weights=gate.weights().tolist(), dynamic_counts=gate.counts.tolist(),
                            training_error_sums=gate.errors.tolist(), speed_edges_mps=[.5,2.]),
                  metrics=result, timing_ms={k:dict(zip(('median','p95'),np.percentile(
                      [r[k] for r in timings],[50,95]).tolist())) for k in timings[0]})
    (out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    print('Saved', out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda:0'], default='cpu')
    parser.add_argument('--wait-gpu',action='store_true',help='Queue behind another WSL benchmark')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.device == 'cuda:0':
        lock = ROOT / 'work/inference-worker/gpu.lock'
        if args.wait_gpu:
            import fcntl
            lock.parent.mkdir(parents=True,exist_ok=True)
            with lock.open('a+') as handle:
                fcntl.flock(handle,fcntl.LOCK_EX)
                run(args.out,torch.device(args.device))
        else:
            with gpu_lane_lock(lock):
                run(args.out,torch.device(args.device))
    else:
        run(args.out, torch.device('cpu'))


if __name__ == '__main__':
    main()
