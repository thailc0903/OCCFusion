"""Isolated Pipeline v2 artifact and authenticated HTTP contracts."""
import hashlib
import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from web.backend.app import pipeline_v2 as pipeline
from web.backend.app.config import Settings
from web.backend.app.main import create_app
from web.backend.tests.auth_support import ensure_user, login

SAFETY = 'forecasting/safety_uq_v1'
MINING = 'mining/hard_cases_v1'
SUMMARY = '/api/pipeline-v2/summary'
IMAGE = '/api/pipeline-v2/image/'


def write(root, path, value):
    dest = root / 'work' / path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(value if isinstance(value, bytes) else json.dumps(value).encode())
    return dest


def test_missing_and_unreadable_reports_do_not_create_data(tmp_path):
    settings = SimpleNamespace(repo_root=tmp_path)
    empty = pipeline.load_pipeline_v2_summary(settings)
    assert empty.pop('analysis_only_no_vehicle_control') is True
    assert len(empty) == 8 and all(value is None for value in empty.values())
    assert not (tmp_path / 'work').exists()
    write(tmp_path, SAFETY + '/safety_uq_report.json', b'{bad')
    write(tmp_path, MINING + '/hard_cases_report.json', b'\xff')
    write(tmp_path, MINING + '/regression_scenario_cards.json', [{'card_id': 'one'}])
    summary = pipeline.load_pipeline_v2_summary(settings)
    assert summary['phase2_safety_uq'] is summary['phase4_hard_cases'] is None
    assert summary['phase4_regression_cards'] == [{'card_id': 'one'}]


@pytest.mark.parametrize('file,key', [
    ('forecasting/temporal_4d_v1/temporal_4d_report.json', 'phase1_temporal_4d_v1'),
    ('forecasting/temporal_4d_v2/temporal_4d_report.json', 'phase1_temporal_4d_v2'),
    ('stress_test/fusion_robustness_v1/robustness_report.json', 'phase3_fusion_robustness'),
    ('video_offline/demo_4d_v1/reconstruction_report.json', 'phase5a_offline_video'),
    ('online_stream/fast_init_benchmark_v1/online_benchmark_report.json', 'phase5b_online_fast_init'),
])
def test_load_one_report(tmp_path, file, key):
    write(tmp_path, file, {'test': key})
    summary = pipeline.load_pipeline_v2_summary(SimpleNamespace(repo_root=tmp_path))
    assert summary[key] == {'test': key}
    assert all(v is None for k, v in summary.items() if k.startswith('phase') and k != key)


@pytest.mark.parametrize('mismatch', ['none', 'digest', 'scene', 'token', 'history', 'protocol'])
def test_legacy_mining_indices_require_verified_matching_anchor(tmp_path, mismatch):
    frame = dict(scene='s', frame_index=18, sample_token='a')
    window = dict(status='ready', scene='s', anchor_token='a', history=[frame])
    if mismatch == 'history':
        frame['sample_token'] = 'b'
    manifest = write(tmp_path, 'forecasting/training_readiness_after_cache_v1/validation_manifest.json',
                     dict(protocol_fingerprint='v1', windows=[window])).read_bytes()
    digest = hashlib.sha256(manifest).hexdigest()
    record = dict(bytes=len(manifest), sha256='x' if mismatch == 'digest' else digest)
    write(tmp_path, 'forecasting/temporal_4d_v2/temporal_4d_report.json',
          dict(protocol_fingerprint='v2' if mismatch == 'protocol' else 'v1',
               provenance=dict(validation_manifest=record)))
    row = dict(scene_name='other' if mismatch == 'scene' else 's', anchor_frame_index=17,
               anchor_sample_token='b' if mismatch == 'token' else 'a')
    path = write(tmp_path, MINING + '/hard_cases_report.json', dict(top_hard_cases=[row]))
    write(tmp_path, MINING + '/regression_scenario_cards.json', [row])
    result = pipeline.load_pipeline_v2_summary(SimpleNamespace(repo_root=tmp_path))
    for actual in [result['phase4_hard_cases']['top_hard_cases'][0], result['phase4_regression_cards'][0]]:
        expected = dict(row, saved_anchor_frame_index=17, anchor_frame_index=18) if mismatch == 'none' else row
        assert actual == expected
    assert json.loads(path.read_bytes())['top_hard_cases'] == [row]


def test_summary_trims_windows_bins_and_builds_image_urls(tmp_path):
    temp = dict(fitted_temperature=1.5, before=dict(ece=.2, bins=[1]), after=dict(ece=.1))
    write(tmp_path, SAFETY + '/safety_uq_report.json', dict(
        window_count=3, windows=['excluded'], temperature_scaling=temp,
        rendered_plots=['plots/one.png', 'wrong.txt', 'bad name.png']))
    path = write(tmp_path, MINING + '/hard_cases_report.json', dict(
        top_hard_cases=[{'montage_path': 'dir/six.jpg'}, {'montage_path': 'bad.gif'}, {}]))
    original = path.read_bytes()
    result = pipeline.load_pipeline_v2_summary(SimpleNamespace(repo_root=tmp_path))
    phase = result['phase2_safety_uq']
    assert 'windows' not in phase and 'bins' not in phase['temperature_scaling']['before']
    assert phase['temperature_scaling']['after']['ece'] == .1
    assert phase['plots'] == [{'filename': 'one.png', 'url': IMAGE + 'safety_plot/one.png'}]
    first, second, third = result['phase4_hard_cases']['top_hard_cases']
    assert first['montage_url'] == IMAGE + 'montage/six.jpg'
    assert 'montage_url' not in second and 'montage_url' not in third
    assert path.read_bytes() == original


@pytest.mark.parametrize('category,filename,code', [
    ('montage', '../image.png', 400), ('safety_plot', 'sub/image.jpg', 400),
    ('montage', 'frame.svg', 400), ('montage', 'x'*129+'.png', 400),
    ('montage', 'x.png.json', 400), ('montage', 'x y.jpg', 400),
    ('unknown', 'frame.png', 404), ('montage', 'missing.png', 404),
])
def test_image_contract(tmp_path, category, filename, code):
    with pytest.raises(HTTPException) as exc:
        pipeline.resolve_pipeline_v2_image(SimpleNamespace(repo_root=tmp_path), category, filename)
    assert exc.value.status_code == code


def test_image_symlink_cannot_leave_artifact_directory(tmp_path):
    outside = write(tmp_path, 'outside.png', b'outside')
    link = tmp_path / 'work' / SAFETY / 'plots' / 'link.png'
    link.parent.mkdir(parents=True)
    link.symlink_to(outside)
    with pytest.raises(HTTPException) as exc:
        pipeline.resolve_pipeline_v2_image(SimpleNamespace(repo_root=tmp_path), 'safety_plot', link.name)
    assert exc.value.status_code == 404


@pytest.fixture
def app(tmp_path, monkeypatch):
    runs = tmp_path/'runs'
    runs.mkdir()
    dataset = tmp_path/'data'
    dataset.mkdir()
    monkeypatch.setattr(pipeline, '_resolve_repo_root', lambda settings: tmp_path)
    write(tmp_path, SAFETY + '/safety_uq_report.json', {'window_count': 2})
    write(tmp_path, SAFETY + '/plots/plot.png', b'fixture-png')
    write(tmp_path, MINING + '/montages/six.jpeg', b'fixture-jpeg')
    return create_app(Settings(runs, (dataset,), state_root=tmp_path/'state'))


@pytest.mark.parametrize('url', [SUMMARY, IMAGE+'montage/six.jpeg', IMAGE+'safety_plot/plot.png'])
def test_session_required(app, url):
    with TestClient(app) as client:
        assert client.get(url).status_code == 401


@pytest.mark.parametrize('role', ['engineer', 'reviewer'])
def test_both_roles_read_only(app, role):
    ensure_user(app, 'fixture_user', role)
    with TestClient(app) as client:
        login(client, 'fixture_user')
        response = client.get(SUMMARY)
        assert response.status_code == 200
        assert response.json()['phase2_safety_uq']['window_count'] == 2
        assert client.post(SUMMARY).status_code == 405
        for name, mime, data in [('safety_plot/plot.png', 'image/png', b'fixture-png'),
                                 ('montage/six.jpeg', 'image/jpeg', b'fixture-jpeg')]:
            response = client.get(IMAGE + name)
            assert response.status_code == 200 and response.content == data
            assert response.headers['content-type'] == mime
            assert response.headers['cache-control'] == 'no-store'
            assert response.headers['x-content-type-options'] == 'nosniff'
        assert client.get(IMAGE + 'montage/plot.png').status_code == 404
