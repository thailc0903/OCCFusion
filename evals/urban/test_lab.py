"""Evidence checks for the 26-window lab, its two replay paths and the CPU/GPU pair."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(os.getenv('RAV25_LAB_OUTPUT', '.'))
PREVIEW = Path(os.getenv('RAV25_LAB_PREVIEW', ROOT / 'preview'))
pytestmark = pytest.mark.skipif(not os.getenv('RAV25_LAB_OUTPUT'), reason='Set RAV25_LAB_OUTPUT to the lab output')


def read(file):
    return json.loads((ROOT / file).read_bytes())


@pytest.fixture(scope='module')
def lab():
    data = read('urban/report.json')
    assert data['analysis_only_no_vehicle_control'] and not data['downstream_allowed']
    assert data['review_status'] == 'pending_engineer_review' and not data['vlm_enabled']
    assert len(data['windows']) == 26
    return data


def test_partitions_and_training(lab):
    split = lab['split']
    assert [len(split[k]) for k in ['gate','temperature','quantile','validation']] == [12,6,6,26]
    scenes = [{x['scene'] for x in rows} for rows in split.values()]
    assert len(set.union(*scenes)) == sum(map(len, scenes)) == 10
    gate = lab['gate']
    assert all(n > 0 for n in gate['dynamic_counts'])
    np.testing.assert_array_equal(gate['weights'], np.argmin(gate['training_error_sums'],axis=1)*.25)
    fit=lab['priority_fit']
    assert fit['samples']==180 and len(fit['grid'])==10
    allowed=[r for r in fit['grid'] if r['tp']>=fit['grid'][0]['tp']*.98]
    assert min(allowed,key=lambda r:(r['fp'],-r['tp'],r['threshold']))['threshold']==fit['threshold']
    assert 0<=lab['set_sizes']['baseline']<=lab['set_sizes']['current']<=17


@pytest.mark.parametrize('index',range(26))
def test_inspectable_anchors(lab,index):
    row = lab['windows'][index]
    token = row['anchor_sample_token']
    assert token == lab['split']['validation'][index]['token']
    assert row['review_status']=='pending_engineer_review'
    filename = ROOT / 'urban' / (token + '.npz')
    assert hashlib.sha256(filename.read_bytes()).hexdigest() == row['artifact_sha256']
    with np.load(filename,allow_pickle=False) as data:
        assert data['anchor'].shape == (200,200,16)
        labels, flow = data['forecast'], data['flow_mps']
        assert labels.shape == (3,200,200,16) and labels.max() <= 16
        assert flow.shape == (*labels.shape,3) and np.isfinite(flow).all()
        moved = np.any(flow!=0,axis=-1)
        assert np.isin(labels[moved],[2,3,4,5,6,7,9,10]).all()
        for layer in ('uncertain','ray_conflict','footprint','shadow'):
            assert data[layer].shape==(200,200)
        alert = data['confirmed']
        assert alert.dtype == bool and alert.shape==(3,200,200)
        np.testing.assert_array_equal(alert,data['support']>=lab['priority_fit']['threshold'])
        assert not (alert & ~np.isin(labels[...,4:14],[1,2,3,4,5,6,7,8,9,10,15,16]).any(-1)).any()
    assert len(row['oriented_exposure']['steps'])==3


def test_targets_are_separate_from_case_ranking(lab):
    audit = read('urban/audit.json')
    assert len(audit['events'])==sum(audit['counts'].values())==78
    assert len(audit['shifted']['events'])==312
    for group in (audit,audit['shifted']):
        for key in ('tp','fp','tn','fn'):
            assert sum(r['priority_event']==key for r in group['events'])==group['priority_counts'][key]
        assert all(e['priority_event']==e['event'] or (e['event'],e['priority_event']) in
                   [('tp','fn'),('fp','tn')] for e in group['events'])
    assert all(0<=r['valid_voxels']<=r['footprint_voxels'] for r in audit['events'])
    assert audit['before']['sample_count']==audit['after']['sample_count']>0
    assert all(0<=c<=1 for c in lab['coverage'].values())
    assert lab['metrics']['hybrid']['occupancy']==lab['metrics']['temporal']['occupancy']
    ranking = read('urban-mining/hard_cases_report.json')
    assert not ranking['vlm_enabled']
    order = sorted(lab['windows'],key=lambda w:-w['hard_case_scoring']['total_hard_case_score'])
    assert [w['anchor_sample_token'] for w in ranking['top_hard_cases']]==[w['anchor_sample_token'] for w in order[:5]]


@pytest.fixture(scope='module')
def ray_stream():
    preview = json.loads((PREVIEW / 'preview.json').read_bytes())
    with np.load(PREVIEW/'visibility.npz',allow_pickle=False) as archive:
        return preview, archive['states']


@pytest.mark.parametrize('index',range(81))
def test_ray_replay_has_unique_sensor_state(ray_stream,index):
    preview, states = ray_stream
    state = states[index]
    assert state.shape==(200,200) and set(np.unique(state))=={0,1,2,3}
    row = preview['frames'][index]
    assert 0 < row['kernel_ms'] <= row['with_io_ms']
    assert row['frame_index']==(index if index<40 else index-40)
    assert len({f['token'] for f in preview['frames']})==81


def test_video_source_and_causality():
    offline = read('video-offline/video.json')
    assert offline['mode']=='offline' and not offline['metric_depth']
    with np.load(ROOT/'video-offline/pseudo4d.npz',allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive['observed'],np.isfinite(archive['motion_pixels']))
        assert archive['labels'].shape==(200,200,16)
        assert len(archive['observed'])==len(offline['frames'])
    if (ROOT/'video-online/video.json').exists():
        online = read('video-online/video.json')
        assert online['mode']=='online_replay' and not online['frames'][0]['verified']
        assert 'gaussian_proxies' not in online
        assert len(online['frames'])==len(offline['frames'])
        for a,b in zip(online['frames'],offline['frames']):
            assert a['time_s']==b['time_s'] and a['verified']==b['verified']
        if (ROOT/'replay-10hz/video.json').exists():
            paced = read('replay-10hz/video.json')
            assert paced['schedule']['hz'] == 10
            assert len(paced['frames']) == len(online['frames'])
            for a,b in zip(paced['frames'],online['frames']):
                for field in ('time_s','verified','tracks','moving_pixel_count'):
                    assert a.get(field) == b.get(field)
                assert a['late'] == (a['response_ms'] > 100)
            assert paced['schedule']['missed'] == sum(r['late'] for r in paced['frames'])


@pytest.mark.parametrize('name',['temporal','kinematic','hybrid'])
def test_device_agreement(lab,name):
    if not (ROOT/'urban-gpu/report.json').exists():
        pytest.skip('Needs a second run with --device cuda:0')
    gpu = read('urban-gpu/report.json')
    assert gpu['device']=='cuda:0' and lab['device']=='cpu'
    assert gpu['split']==lab['split'] and gpu['checkpoint']==lab['checkpoint']
    assert gpu['gate']['weights']==lab['gate']['weights']
    assert gpu['priority_fit']==lab['priority_fit']
    g,c=gpu['metrics'][name],lab['metrics'][name]
    for x,y in zip(g['occupancy'],c['occupancy']):
        for k in ('occupancy_iou','semantic_miou'):
            assert x[k] == pytest.approx(y[k],abs=1e-4)
    for k in ('pooled_dynamic_epe_mps','ADE_m','FDE_m','moving_ADE_m','moving_FDE_m'):
        assert g['flow'][k]==pytest.approx(c['flow'][k],abs=.001)
