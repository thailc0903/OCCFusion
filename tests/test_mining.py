"""Hard-case thresholds, review workflow and offline CLI. No external requests."""
import json
import sys
import urllib.error
from unittest.mock import Mock

import pytest

from tools.mining import hard_case_miner as miner


@pytest.mark.parametrize('record,tag', [
    ({}, 'NOMINAL_URBAN_MONITOR'),
    ({'physics_guard': {'alg_3a_ray_casting': {'violation_rate': .0149}}}, 'NOMINAL_URBAN_MONITOR'),
    ({'physics_guard': {'alg_3a_ray_casting': {'violation_rate': .015}}}, 'RAY_GHOST_CLUTTER'),
    ({'physics_guard': {'alg_3b_ground_floating': {'floating_violation_voxels': 1}}}, 'FLOATING_DYNAMIC_ARTIFACT'),
    ({'physics_guard': {'alg_3c_cross_modal': {'det_without_occ_count': 1}}}, 'DETECTION_WITHOUT_OCCUPANCY'),
    ({'physics_guard': {'alg_3e_extrinsic_drift': {'drift_detected': True}}}, 'EXTRINSIC_DRIFT_WARNING'),
    ({'risk_field': {'nominal_risk_level': 'HIGH_RISK'}}, 'HIGH_COLLISION_CORRIDOR_RISK'),
    ({'occlusion_shadow': {'max_shadow_risk': .45}}, 'HEAVY_OCCLUSION_SHADOW'),
    ({'uncertainty': {'p95_aleatoric_entropy': .35}}, 'HIGH_ALEATORIC_UNCERTAINTY'),
])
def test_taxonomy_boundaries(record, tag):
    assert miner.score_hard_case_window(record)['odd_taxonomy_tags'] == [tag]


@pytest.mark.parametrize('record,expected', [
    ({'physics_guard': {'composite_physics_violation_score': 1}}, .25),
    ({'physics_guard': {'alg_3c_cross_modal': {'det_without_occ_count': 10}}}, .15),
    ({'uncertainty': {'p95_aleatoric_entropy': .5}}, .14),
    ({'conformal_uq': {'mean_conformal_set_size': 5}}, .04),
    ({'uncertainty': {'temporal_disagreement_rate': .4}}, .15),
    ({'risk_field': {'nominal_risk_score': .6}}, .15),
])
def test_scoring_weights(record, expected):
    assert miner.score_hard_case_window(record)['total_hard_case_score'] == expected


@pytest.mark.parametrize('tags,scenario', [
    ([], 'rain_s2'), (['HEAVY_OCCLUSION_SHADOW'], 'fog_s2'),
    (['HEAVY_OCCLUSION_SHADOW', 'RAY_GHOST_CLUTTER'], 'rain_s3'),
    (['RAY_GHOST_CLUTTER', 'EXTRINSIC_DRIFT_WARNING'], 'extrinsic_drift_2deg'),
])
def test_card_priority_and_review(tags, scenario):
    case = dict(scene_name='scene-A', anchor_frame_index=7, anchor_sample_token='xyz',
                hard_case_scoring={'odd_taxonomy_tags': tags})
    card, = miner.build_regression_scenario_cards([case])
    assert card['card_id'] == 'ODD_REG_01_scene-A_f007'
    assert card['recommended_phase3_stress_scenario'] == scenario
    assert card['acceptance_gate']['require_engineer_signoff'] is True


@pytest.mark.parametrize('error', [TimeoutError(), urllib.error.URLError('unavailable'),
                                   KeyError('choices'), json.JSONDecodeError('bad json', '', 0)])
def test_vlm_failure_requires_review(monkeypatch, error):
    monkeypatch.setattr(miner.urllib.request, 'urlopen', Mock(side_effect=error))
    response = miner.query_openai_vision_diagnosis({}, None, 'dummy-key')
    assert response['status'] == 'vlm_error_fallback'
    assert response['review_status'] == 'pending_engineer_review'
    assert 'dummy-key' not in json.dumps(response)


def test_six_camera_order_excludes_non_keyframes(tmp_path):
    image = pytest.importorskip('PIL.Image')
    data = tmp_path / 'v1.0-mini'
    data.mkdir()
    sensors, calibrations, samples = [], [], []
    for i, name in enumerate(miner.CAM_GRID_ORDER):
        image.new('RGB', (60, 40), (i*36, 80, 50)).save(tmp_path / f'{i}.png')
        sensors.append(dict(channel=name, token=i))
        calibrations.append(dict(token=i, sensor_token=i))
        samples.append(dict(is_key_frame=True, sample_token='x', calibrated_sensor_token=i, filename=f'{i}.png'))
    samples.append(dict(samples[0], is_key_frame=False, filename='4.png'))
    for name, rows in [('sample_data', samples), ('sensor', sensors), ('calibrated_sensor', calibrations)]:
        (data / (name + '.json')).write_text(json.dumps(rows))
    output = tmp_path / 'grid.jpg'
    assert miner.build_six_cam_montage('absent', tmp_path, output) is None
    assert not output.exists()
    miner.build_six_cam_montage('x', tmp_path, output, tile_size=(180, 60))
    with image.open(output) as grid:
        assert grid.size == (540, 120)
        for i in range(6):
            assert abs(grid.getpixel((90 + 180*(i % 3), 45 + 60*(i // 3)))[0] - i*36) <= 3


@pytest.mark.parametrize('top_k,order', [(1, [1]), (2, [1, 2]), (10, [1, 2, 0])])
def test_no_vlm_cli_ranking_and_replay(monkeypatch, tmp_path, top_k, order):
    rows = []
    for idx, score in enumerate((.2, .8, .8)):
        rows.append(dict(scene_name='fixture', anchor_frame_index=idx, anchor_sample_token=str(idx),
                         physics_guard=dict(alg_3a_ray_casting={}, alg_3b_ground_floating={},
                                            alg_3c_cross_modal={}, alg_3e_extrinsic_drift={}),
                         risk_field=dict(nominal_risk_level='SAFE', nominal_risk_score=score,
                                         nominal_min_ttc_s=None), occlusion_shadow=dict(max_shadow_risk=0)))
    source = tmp_path / 'safety.json'
    source.write_text(json.dumps({'windows': rows}))
    out = tmp_path / 'output'
    monkeypatch.setattr(miner, 'ROOT', tmp_path)
    monkeypatch.setenv('OPENAI_API_KEY', 'dummy-do-not-use')
    request = Mock(side_effect=AssertionError('unexpected request'))
    monkeypatch.setattr(miner.urllib.request, 'urlopen', request)
    monkeypatch.setattr(sys, 'argv', ['miner', '--no-vlm', '--top-k', str(top_k), '--safety-report',
                                     str(source), '--out-dir', str(out), '--dataroot', str(tmp_path)])
    assert miner.main() == 0
    request.assert_not_called()
    report = json.loads((out / 'hard_cases_report.json').read_bytes())
    assert report['vlm_enabled'] is False and report['total_windows_scanned'] == 3
    assert [r['anchor_frame_index'] for r in report['top_hard_cases']] == order
    assert all(r['vlm_assistant']['review_status'] == 'pending_engineer_review' for r in report['top_hard_cases'])
    cards = json.loads((out / 'regression_scenario_cards.json').read_bytes())
    assert cards == miner.build_regression_scenario_cards(report['top_hard_cases'])
