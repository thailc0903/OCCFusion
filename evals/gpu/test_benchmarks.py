"""Audit a fresh, full mini GPU suite without launching another forward."""
import csv
import hashlib
import json
import os
from pathlib import Path
from statistics import median

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(os.getenv('RAV25_GPU_OUTPUT', '.'))
pytestmark = pytest.mark.skipif(not os.getenv('RAV25_GPU_OUTPUT'), reason='Set RAV25_GPU_OUTPUT to a full benchmark run')


def read(path):
    return json.loads(path.read_bytes())


@pytest.fixture(scope='module')
def frame_data():
    detection, occupancy = OUT / 'detection', OUT / 'occupancy'
    rows = read(detection / 'manifest.json')['identity']['frames']
    frames = read(occupancy / 'manifest.json')['frames']
    assert len(rows) == len(frames) == 81
    return (rows, frames, read(detection / 'progress.json')['frames'],
            read(occupancy / 'progress.json')['frames'])


@pytest.mark.parametrize('ordinal', range(81))
def test_same_sensor_frame_and_fresh_predictions(frame_data, ordinal):
    rows, frames, detections, occupancy = frame_data
    det, occ = rows[ordinal], frames[ordinal]
    token = det['sample_token']
    for field in ('sample_token', 'scene', 'frame_index', 'timestamp_us', 'reference_timestamp_us',
                  'lidar_sample_data_token', 'lidar_filename'):
        assert det[field] == occ[field]
    folder = (OUT / 'detection' / detections[token]['prediction_directory']).resolve()
    assert folder.parent == (OUT / 'detection/frames' / token).resolve()
    receipt = read(folder / 'prediction_commit.json')
    assert receipt['status'] == 'complete' and receipt['origin'] == 'benchmark'
    assert receipt['input_fingerprint'] == det['input_fingerprint']
    raw = (folder / 'detections.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == receipt['artifacts']['detections.json']['sha256']
    assert json.loads(raw)['sample_token'] == receipt['sample_token'] == token
    state = occupancy[token]
    if occ['frame_index'] == 0:
        assert state['status'] == 'failed' and state['error']['stage'] == 'input_validation'
        assert 'prediction_dir' not in state
        return
    assert state['status'] == 'success'
    for kind, directory, filename in [('prediction', 'frames', 'occupancy.npz'),
                                      ('evaluation', 'evaluations', 'evaluation.json')]:
        folder = Path(state[kind + '_dir']).resolve()
        assert folder.parent == (OUT / 'occupancy' / directory / token).resolve()
        raw = (folder / filename).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == state[kind + '_sha256']
    result, = json.loads(raw)['frames']
    assert result['sample_token'] == token and result['reference_check']['passed']
    assert result['prediction_sha256'] == state['prediction_sha256']


@pytest.mark.parametrize('task,completed', [('detection', 81), ('occupancy', 79)])
def test_new_forwards_and_warm_timings(task, completed):
    folder = OUT / task
    report = read(folder / 'benchmark_report.json')
    with (folder / 'timings.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if task == 'occupancy' and len(report['sessions']) > 1:
        from tools.urban_lab.session_audit import occupancy_forwards
        valid = occupancy_forwards(folder, report)
    else:
        assert len(rows) == len({row['sample_token'] for row in rows}) == 81
        valid = [row for row in rows if row['forward_s']]
        assert [row['warmup'] for row in valid] == ['True'] + ['False'] * (completed - 1)
    assert len(valid) == completed
    assert all(row.get('source', row.get('prediction_source')) == 'new' for row in valid)
    assert all(float(row['forward_s']) > 0 for row in valid)
    assert report['allocator']['peak_allocated_bytes'] == max(int(r['peak_allocated_bytes']) for r in valid)
    warm = [row for row in valid if row['warmup'] == 'False']
    for key, subset in [('all_completed_forwards', valid), ('excluding_marked_warmup', warm)]:
        stats = report['latency_all_invocations'][key]
        times = [float(row['forward_s']) for row in subset]
        assert stats['sample_count'] == len(times)
        assert stats['median_s'] == pytest.approx(median(times))
        assert stats['p95_s'] == pytest.approx(np.percentile(times, 95))


def test_causal_occupancy_subset():
    report = read(OUT / 'occupancy/benchmark_report.json')
    assert report['status'] == 'partial'
    assert report['reference_check']['passed']
    assert report['successful_frame_count'] == 79 and report['failed_frame_count'] == 2
    missing = report['missing_frames']
    assert {(r['scene'], r['frame_index']) for r in missing} == {('scene-0103', 0), ('scene-0916', 0)}
    for row in missing:
        assert row['error']['stage'] == 'input_validation'
        assert 'No radar sweep at or before' in row['error']['message']
    saved = read(ROOT / 'work_dirs/benchmark_mini_val/metrics_pooled.json')
    actual = read(OUT / 'occupancy/metrics_pooled.json')
    assert actual['sample_tokens'] == saved['sample_tokens']
    assert actual['metrics']['valid_voxel_count'] == saved['metrics']['valid_voxel_count']
    for name in ('occupancy_iou', 'semantic_miou'):
        assert actual['metrics'][name] == pytest.approx(saved['metrics'][name], abs=1e-4)


def test_official_detection_metrics():
    saved = read(ROOT / 'work_dirs/benchmark_detection_mini_val/benchmark_report.json')
    report = read(OUT / 'detection/benchmark_report.json')
    assert report['status'] == 'complete' and report['successful_frames'] == 81
    for key in ('mAP', 'NDS', 'per_class_ap', 'tp_errors'):
        assert report['metrics'][key] == pytest.approx(saved['metrics'][key], abs=1e-4)


@pytest.mark.parametrize('horizon', [0, 1, 2])
@pytest.mark.parametrize('tier', ['persistence_v1', 'kinematic_prior_v1', 'temporal_4d_full_v1'])
def test_cuda_vs_cpu_replay(tier, horizon):
    gpu = read(OUT / 'temporal.json')
    cpu = read(OUT / 'temporal-cpu.json')
    assert gpu['device'].startswith('cuda') and cpu['device'] == 'cpu'
    assert gpu['window_count'] == cpu['window_count'] == 26
    assert gpu['checkpoint'] == cpu['checkpoint']
    assert gpu['protocol_fingerprint'] == cpu['protocol_fingerprint']
    g = gpu['results'][tier]['occupancy_by_horizon'][horizon]
    c = cpu['results'][tier]['occupancy_by_horizon'][horizon]
    assert g['horizon_us'] == c['horizon_us'] == 500000 * (1 + horizon)
    assert g['valid_voxel_count'] == c['valid_voxel_count']
    for name in ('occupancy_iou', 'semantic_miou'):
        assert g[name] == pytest.approx(c[name], abs=1e-4)


def test_cuda_motion_and_timings():
    gpu = read(OUT / 'temporal.json')
    cpu = read(OUT / 'temporal-cpu.json')
    times = gpu['learned_forward_ms']
    assert len(times) == 26 and min(times) > 0 and gpu['peak_allocated_bytes'] > 0
    assert gpu['warm_median_ms'] == pytest.approx(median(times[1:]))
    assert gpu['warm_p95_ms'] == pytest.approx(np.percentile(times[1:], 95))
    for tier in cpu['results']:
        for name in ('pooled_dynamic_epe_mps', 'pooled_moving_epe_mps', 'pooled_static_epe_mps',
                     'ADE_m', 'FDE_m', 'moving_ADE_m', 'moving_FDE_m'):
            assert gpu['results'][tier]['flow_and_trajectory'][name] == pytest.approx(
                cpu['results'][tier]['flow_and_trajectory'][name], abs=.001)


@pytest.mark.parametrize('config', ['CR', 'CL', 'CLR', 'ADAPTIVE_ENSEMBLE'])
@pytest.mark.parametrize('scenario', ['clean', 'rain_s2', 'rain_s3', 'fog_s2', 'cam_front_drop', 'extrinsic_drift_2deg'])
def test_fresh_fusion_matrix(config, scenario):
    folder = OUT/'stress-bounded' if (OUT/'stress-bounded').is_dir() else OUT/'stress'
    actual = read(folder/'robustness_report.json')
    saved = read(ROOT / 'work/stress_test/fusion_robustness_v1/robustness_report.json')
    assert len(actual['results']) == 24 and actual['evaluated_frames'] == saved['evaluated_frames']
    assert actual['configs'] == ['CR', 'CL', 'CLR'] and actual['seed'] == 42
    def select(report):
        row, = [r for r in report['results'] if (r['config'], r['scenario']) == (config, scenario)]
        return row
    new, old = select(actual), select(saved)
    assert new['frame_count'] == len(new['frame_latency_ms']) == 4
    assert min(new['frame_latency_ms']) > 0
    assert round(median(new['frame_latency_ms']), 1) == new['median_latency_ms']
    assert new['input_mode'] == ('clean_real' if scenario == 'clean' else 'simulated_corruption')
    if config != 'ADAPTIVE_ENSEMBLE':
        assert [p['seed'] for p in new['provenance']] == [42, 59, 76, 93]
        assert all(p['scenario'] == scenario for p in new['provenance'])
        assert new['peak_vram_mb'] > 0
        if actual.get('release_above_mib'):
            assert len(new['reserved_mib'])==4
            assert len(new['cache_release_ms'])==sum(n>actual['release_above_mib'] for n in new['reserved_mib'])
    else:
        assert set(new['health_weights']) == {'CR', 'CL', 'CLR'}
    for metric in ('iou_pct', 'miou_pct'):
        assert new[metric] == pytest.approx(old[metric], abs=.05)


def test_stream_cache_and_timing():
    report = read(OUT / 'online/online_benchmark_report.json')
    frames = report['frames']
    assert report['fp16'] and len(frames) == 6
    assert [f['role'] for f in frames] == ['cold_csr_build'] + ['warm_cached_csr'] * 5
    assert all(f['peak_vram_mb'] > 0 and f['prep_ms'] > 0 for f in frames)
    stats = report['csr_cache_stats']
    assert stats['patched_modules'] == stats['misses'] == 3 and stats['hits'] == 15
    warm = median(f['forward_ms'] for f in frames[1:])
    assert warm == report['warm_median_forward_ms']
    assert round(1000 / warm, 2) == report['warm_forward_fps']
    assert round(frames[0]['forward_ms'] / warm, 2) == report['csr_cache_speedup_x']
