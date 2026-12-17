"""Rebuild every forecast from verified local inputs, one window at a time."""
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import pytest
import torch

from tools.forecasting import evaluation
from tools.forecasting.flow_gt import AnnotationFlowIndex, FlowMetricsAccumulator, STATIC_BACKGROUND_CLASS_IDS
from tools.forecasting.kinematic_priors import SavedDetectionVelocityIndex, materialize_horizon_priors
from tools.forecasting.temporal_model import Temporal4DOccFlowNet
from tools.train_temporal_4d import VerifiedAssetLoader, load_causal_window_inputs, load_offline_window_targets

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'work/forecasting'
RUN = DATA / 'temporal_4d_v2'
SPLIT = DATA / 'training_readiness_after_cache_v1'
TIERS = ('persistence_v1', 'kinematic_prior_v1', 'temporal_4d_full_v1')


def read(path):
    return json.loads(path.read_bytes())


def verified(path, record):
    content = path.read_bytes()
    assert len(content) == record['bytes']
    assert hashlib.sha256(content).hexdigest() == record['sha256']


def ready_windows(report):
    ready = {}
    for split, count in [('train', 147), ('validation', 26)]:
        path = SPLIT / f'{split}_manifest.json'
        verified(path, report['provenance'][split + '_manifest'])
        manifest = read(path)
        assert manifest['protocol_fingerprint'] == report['protocol_fingerprint']
        rows = [w for w in manifest['windows'] if w['status'] == 'ready']
        assert len(rows) == len({w['anchor_token'] for w in rows}) == count
        for row in rows:
            history, future = row['history'], row['future']
            assert len(history) == len(future) == 3
            assert {f['scene'] for f in history + future} == {row['scene']}
            assert history[-1]['sample_token'] == row['anchor_token']
            times = [f['reference_timestamp_us'] for f in history + future]
            assert times == sorted(set(times))
            assert times[2] == row['input_cutoff_us'] == row['anchor_timestamp_us']
        ready[split] = rows
    assert {w['scene'] for w in ready['train']}.isdisjoint(w['scene'] for w in ready['validation'])
    return ready['validation']


@torch.inference_mode()
def forecast(model, prior, device):
    logits, flow = materialize_horizon_priors(
        prior.aligned_labels, prior.aligned_prob, prior.aligned_valid, prior.fused_flow_bev)
    tensors = [torch.from_numpy(x[None]).to(device) for x in (
        prior.aligned_labels, prior.aligned_prob, prior.aligned_valid, prior.rel_times_s,
        prior.fused_flow_bev, prior.source_conf_bev, logits, flow)]
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    out = model(*tensors)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    forward_ms = (time.perf_counter() - start) * 1000
    labels = out['occ_logits'][0].argmax(dim=-1).cpu().numpy().astype(np.uint8)
    velocity = out['flow_mps'][0].cpu().numpy()
    velocity[np.isin(labels, (0, *STATIC_BACKGROUND_CLASS_IDS))] = 0
    return {
        TIERS[0]: (np.repeat(prior.aligned_labels[-1:], 3, axis=0), np.zeros_like(flow)),
        TIERS[1]: (logits.argmax(axis=-1).astype(np.uint8), flow),
        TIERS[2]: (labels, velocity),
    }, forward_ms


@pytest.fixture(scope='module')
def replay():
    report = read(RUN / 'temporal_4d_report.json')
    windows = ready_windows(report)
    checkpoint = RUN / 'checkpoint_temporal_4d.pt'
    verified(checkpoint, report['model']['checkpoint_record'])
    payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert payload['protocol_fingerprint'] == report['protocol_fingerprint']
    model = Temporal4DOccFlowNet(bev_dim=payload['bev_dim']).eval()
    model.load_state_dict(payload['state_dict'], strict=True)
    device = torch.device(os.getenv('RAV25_TEMPORAL_DEVICE', 'cpu'))
    model.to(device)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    loader = VerifiedAssetLoader(AnnotationFlowIndex(ROOT / 'data/nuscenes'))
    detector = SavedDetectionVelocityIndex(ROOT / 'work_dirs/benchmark_detection_mini_val')
    matrices = {name: np.zeros((3, 17, 17), dtype='int64') for name in TIERS}
    accumulators = {name: FlowMetricsAccumulator() for name in TIERS}
    for window in windows:
        prior = load_causal_window_inputs(window, loader, detector)
        predictions, elapsed = forecast(model, prior, device)
        times.append(elapsed)
        # No target or future metadata is passed to forecast().
        targets, flows, tracks = load_offline_window_targets(window, loader)
        for name, (labels, velocity) in predictions.items():
            for h, target in enumerate(targets):
                matrices[name][h] += evaluation.statistics(
                    labels[h], target.labels, target.in_bounds, target.known)
            accumulators[name].update(velocity, flows, tracks, pred_occ_horizons=labels)
    if destination := os.getenv('RAV25_TEMPORAL_REPORT'):
        from tools.evaluate_occupancy import summarize
        results = {}
        for name in TIERS:
            results[name] = dict(occupancy_by_horizon=[
                dict(horizon_us=(i+1)*500000, **summarize(matrix))
                for i, matrix in enumerate(matrices[name])],
                flow_and_trajectory=accumulators[name].summarize())
        benchmark = dict(device=str(device), window_count=len(times), warmup_windows=1,
                         protocol_fingerprint=report['protocol_fingerprint'],
                         checkpoint=report['model']['checkpoint_record'],
                         learned_forward_ms=times, warm_median_ms=float(np.median(times[1:])),
                         warm_p95_ms=float(np.percentile(times[1:], 95)), results=results)
        if device.type == 'cuda':
            benchmark.update(gpu=torch.cuda.get_device_name(device),
                             peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
        Path(destination).write_text(json.dumps(benchmark, indent=2, allow_nan=False))
    return matrices, accumulators


@pytest.mark.parametrize('tier', TIERS)
def test_temporal_metrics(replay, tier):
    from tools.evaluate_occupancy import summarize
    matrices, accumulators = replay
    saved = read(RUN / 'comparison_metrics.json')[tier]
    assert saved['window_count'] == 26
    # The historical neural run used CUDA. Bound CPU rounding differences separately.
    learned = tier == TIERS[2]
    for h, matrix in enumerate(matrices[tier]):
        reference = saved['occupancy_by_horizon'][h]
        assert reference['horizon_us'] == (h+1)*500000
        if not learned:
            np.testing.assert_array_equal(matrix, reference['confusion_matrix'])
        metrics = summarize(matrix)
        assert metrics['valid_voxel_count'] == reference['valid_voxel_count']
        for key in ('occupancy_iou', 'semantic_miou'):
            assert metrics[key] == pytest.approx(reference[key], abs=1e-4 if learned else 1e-10)
    actual = accumulators[tier].summarize()
    for key in ('pooled_dynamic_epe_mps', 'pooled_moving_epe_mps', 'pooled_static_epe_mps',
                'ADE_m', 'FDE_m', 'moving_ADE_m', 'moving_FDE_m'):
        assert actual[key] == pytest.approx(saved['flow_and_trajectory'][key], abs=.001 if learned else 1e-6)
    print(tier, 'IoU, mIoU', [(summarize(m)['occupancy_iou'], summarize(m)['semantic_miou'])
                              for m in matrices[tier]], 'EPE, ADE, FDE',
          actual['pooled_dynamic_epe_mps'], actual['ADE_m'], actual['FDE_m'])
