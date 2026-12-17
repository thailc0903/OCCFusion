"""Replay CPU phases on real inputs. Audit saved GPU benchmarks separately."""
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from tools.mining.hard_case_miner import build_regression_scenario_cards, score_hard_case_window
from tools.video_offline import reconstruct_video_4d as video

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'work'
FORECAST = WORK / 'forecasting'


def read(path):
    return json.loads(path.read_bytes())


@pytest.fixture(scope='module')
def output():
    # Both CLIs resolve their output paths against the checkout.
    if os.environ.get('RAV25_EVAL_OUTPUT'):
        path = Path(os.environ['RAV25_EVAL_OUTPUT']).resolve()
        assert path.is_relative_to(WORK.resolve())
        path.mkdir(parents=True, exist_ok=False)
        yield path
    else:
        with TemporaryDirectory(dir=WORK, prefix='eval-replay-') as tmp:
            yield Path(tmp)


@pytest.fixture(scope='module')
def safety(output):
    subprocess.run([sys.executable, 'tools/run_phase2_safety_uq.py', '--out-dir', str(output/'safety')],
                   cwd=ROOT, check=True)
    return read(output / 'safety/safety_uq_report.json')


@pytest.fixture(scope='module')
def manifest():
    return read(FORECAST / 'training_readiness_after_cache_v1/validation_manifest.json')


@pytest.mark.parametrize('index', range(26))
def test_window_identity_and_cpu_replay(index, safety, manifest, output):
    windows = [w for w in manifest['windows'] if w['status'] == 'ready']
    assert safety['window_count'] == len(windows) == len(safety['windows']) == 26
    row = safety['windows'][index]
    anchor = windows[index]['history'][-1]
    assert row['anchor_sample_token'] == anchor['sample_token']
    assert row['scene_name'] == anchor['scene']
    assert row['anchor_frame_index'] == anchor['frame_index']
    assert row['split_role'] == ('evaluation' if index % 2 else 'calibration')
    path = output / 'safety/per_window' / f"{anchor['scene']}_f{anchor['frame_index']:03d}.json"
    assert read(path) == row
    # Historical v1 used a filtered window ordinal in the frame field. Match by token.
    old = read(FORECAST / 'safety_uq_v1/safety_uq_report.json')['windows']
    ref, = [w for w in old if w['anchor_sample_token'] == anchor['sample_token']]
    for key in ('physics_guard', 'conformal_uq', 'uncertainty', 'occlusion_shadow', 'risk_field'):
        assert row[key] == ref[key]
    assert row['risk_field']['analysis_only_no_vehicle_control']
    nominal = row['risk_field']['corridors']['keep_velocity']
    first = next((s['horizon_s'] for s in nominal['steps'] if s['obstacle_cells']), None)
    assert first == row['risk_field']['nominal_min_ttc_s']


def test_heldout_and_calibration_are_disjoint(safety):
    windows = safety['windows']
    held = [w for w in windows if w['split_role'] == 'evaluation']
    assert len(held) == safety['heldout_eval_conformal_coverage']['eval_window_count'] == 13
    assert len({w['anchor_sample_token'] for w in windows}) == 26
    assert all('empirical_coverage_overall' not in w['conformal_uq']
               for w in windows if w['split_role'] == 'calibration')
    for key in ('overall', 'dynamic', 'geo_occupied'):
        values = [w['conformal_uq']['empirical_coverage_'+key] for w in held]
        assert all(0 <= v <= 1 for v in values)
        assert safety['heldout_eval_conformal_coverage']['mean_'+key] == pytest.approx(np.mean(values), abs=1e-5)
    temp = safety['temperature_scaling']
    assert temp['before']['sample_count'] == temp['after']['sample_count'] > 0
    assert temp['after']['nll_top1'] <= temp['before']['nll_top1']
    assert safety['summary_counts']['high_risk_windows'] == sum(
        w['risk_field']['nominal_risk_level'] == 'HIGH_RISK' for w in windows)
    assert len(safety['rendered_plots']) == 3
    for path in safety['rendered_plots']:
        assert (ROOT / path).read_bytes().startswith(b'\x89PNG')


def test_remine_top_five_without_vlm(safety, output):
    subprocess.run([sys.executable, 'tools/mining/hard_case_miner.py', '--no-vlm',
                    '--safety-report', str(output/'safety/safety_uq_report.json'),
                    '--out-dir', str(output/'mining')], cwd=ROOT, check=True)
    report = read(output / 'mining/hard_cases_report.json')
    assert report['vlm_enabled'] is False
    assert report['total_windows_scanned'] == 26 and report['top_k'] == 5
    ranked = sorted(safety['windows'], key=lambda w: -score_hard_case_window(w)['total_hard_case_score'])
    old = read(WORK / 'mining/hard_cases_v1/hard_cases_report.json')['top_hard_cases']
    cases = report['top_hard_cases']
    assert len(cases) == len(old) == 5
    for case, window, ref in zip(cases, ranked, old):
        assert case['anchor_sample_token'] == window['anchor_sample_token'] == ref['anchor_sample_token']
        assert case['anchor_frame_index'] == window['anchor_frame_index']
        assert case['hard_case_scoring'] == ref['hard_case_scoring']
        assert case['vlm_assistant']['review_status'] == 'pending_engineer_review'
        assert (ROOT / case['montage_path']).is_file()
    assert read(output/'mining/regression_scenario_cards.json') == build_regression_scenario_cards(cases)


@pytest.fixture(scope='module')
def robustness(manifest):
    data = read(WORK / 'stress_test/fusion_robustness_v1/robustness_report.json')
    assert data['analysis_only_no_vehicle_control']
    samples = {w['anchor_token'] for w in manifest['windows']}
    tokens = {f['sample_token'] for f in data['evaluated_frames']}
    assert len(tokens) == len(data['evaluated_frames']) == 4 and tokens <= samples
    assert len(data['results']) == 24
    return data['results']


@pytest.mark.parametrize('config', ['CL', 'CR', 'CLR', 'ADAPTIVE_ENSEMBLE'])
@pytest.mark.parametrize('scenario', ['clean', 'rain_s2', 'rain_s3', 'fog_s2', 'cam_front_drop', 'extrinsic_drift_2deg'])
def test_saved_stress_matrix(robustness, config, scenario):
    row, = [r for r in robustness if r['config'] == config and r['scenario'] == scenario]
    assert row['frame_count'] == 4
    assert row['input_mode'] == ('clean_real' if scenario == 'clean' else 'simulated_corruption')
    assert 0 < row['miou_pct'] < row['iou_pct'] <= 100
    assert row['median_latency_ms'] > 0
    assert (row['peak_vram_mb'] == 0) == (config == 'ADAPTIVE_ENSEMBLE')


def test_offline_video_reconstruction_from_cam_front():
    from types import SimpleNamespace
    folder = WORK / 'video_offline/demo_4d_v1'
    report = read(folder/'reconstruction_report.json')
    frames, source = video._load_frames(SimpleNamespace(
        video=None, frames_dir=None, dataroot='data/nuscenes', nuscenes_scene='scene-0103', max_frames=16))
    assert len(frames) == report['frames_processed'] == 16
    assert source == report['source'] and report['source_kind'] == 'offline_video_decomposed_pseudo_4d'
    result = video.reconstruct_sequence_4d(frames)
    assert result['gaussians_3d'] == read(folder/'gaussians_3d.json')
    with np.load(folder/'occupancy.npz', allow_pickle=False) as saved:
        np.testing.assert_array_equal(result['occupancy_labels'], saved['labels'])
        np.testing.assert_allclose(result['max_softmax_probability'], saved['max_softmax_probability'])


def test_saved_online_timing_and_counters():
    data = read(WORK / 'online_stream/fast_init_benchmark_v1/online_benchmark_report.json')
    frames = data['frames']
    assert len(frames) == 6 and frames[0]['role'] == 'cold_csr_build'
    assert all(f['role'] == 'warm_cached_csr' for f in frames[1:])
    assert [f['stream_state']['frames_seen'] for f in frames] == list(range(1, 7))
    warm = median(f['forward_ms'] for f in frames[1:])
    assert data['cold_frame_forward_ms'] == frames[0]['forward_ms']
    assert data['warm_median_forward_ms'] == warm
    assert data['csr_cache_speedup_x'] == pytest.approx(frames[0]['forward_ms']/warm, abs=.005)
    stats = data['csr_cache_stats']
    assert stats['misses'] == stats['patched_modules'] > 0
    assert stats['hits'] == stats['patched_modules'] * (len(frames)-1)
