"""Counterexamples for sensor-only preview, causal inputs and review evidence."""
import json

import numpy as np
import pytest

from tools.calibration.conformal_uq import HierarchicalConformalCalibrator
from tools.forecasting.flow_gt import DYNAMIC_CLASS_IDS
from tools.urban_lab.algorithms import FlowGate, exact_set_size, motion_bins, oriented_exposure
from tools.urban_lab.audit import corridor_counts
from tools.urban_lab.experiment import partition
from tools.urban_lab.preview import CLEAR_RAY, HIT, SHADOW, UNKNOWN, RayPreview
from tools.urban_lab.video import VideoStream, residual
from tools.urban_lab.view import sensor_comparison


@pytest.mark.parametrize('speed,group', [(0,0),(.49,0),(.5,1),(1.99,1),(2,2),(-2,2)])
@pytest.mark.parametrize('alpha', [0,.25,.5,.75,1])
def test_gate_fits_independent_speed_regimes(speed, group, alpha):
    base = np.array([[speed, 0, 0]], 'f')
    learned = base + np.array([0,4,0], 'f')
    target = base + alpha*(learned-base)
    gate = FlowGate()
    gate.observe(base, learned, target)
    assert motion_bins(base)[0] == group
    assert gate.weights()[group] == alpha
    assert not np.delete(gate.weights(),group).any()
    np.testing.assert_array_equal(gate.predict(np.array([7]),base,learned),target)


@pytest.mark.parametrize('label',range(17))
def test_gate_masks_non_dynamic_voxels(label):
    gate = FlowGate()
    base = np.ones((1,3), 'f')
    assert gate.predict(np.array([label]),base,base*2).any() == (label in DYNAMIC_CLASS_IDS)
    assert (base == 1).all()


@pytest.mark.parametrize('bad', [np.nan,np.inf,-np.inf])
def test_reject_invalid_flow(bad):
    v = np.ones((2,3))
    with pytest.raises(ValueError):
        FlowGate().observe(v,v,v*bad)


@pytest.mark.parametrize('top',range(17))
@pytest.mark.parametrize('confidence', [.13,.55,.995])
def test_set_count_matches_explicit_distribution(top, confidence):
    q = HierarchicalConformalCalibrator(q_free=.98,q_dynamic=.96,q_static=.94)
    expected = sum(1-(confidence if k==top else (1-confidence)/16) <=
                   (q.q_free if k==0 else q.q_dynamic if k in DYNAMIC_CLASS_IDS else q.q_static)
                   for k in range(17))
    assert exact_set_size(np.array([top]),np.array([confidence]),q).item() == expected


def test_no_evidence_is_unknown_and_previous_obstacles_expire():
    stream = RayPreview()
    state = stream.update(np.array([[5.25,.25,0]],'f'),1)
    assert state[110,100] == HIT
    assert (state == SHADOW).any()
    assert stream.update(np.empty((0,3)),2).max() == UNKNOWN
    with pytest.raises(ValueError):
        stream.update(np.empty((0,3)),2)


def test_ground_ray_and_first_return_do_not_clear_shadow():
    stream = RayPreview()
    p = np.array([[10.25,.25,-.1],[20.5,.5,-2.]])
    state = stream.update(p,1)
    assert state[120,100] == HIT and state[141,101] == SHADOW
    assert (stream.update(p[1:],2) == CLEAR_RAY).any()


@pytest.mark.parametrize('theta', [0,np.pi/2,np.pi,-np.pi/2])
def test_oriented_footprint_matches_independent_gt_projection(theta):
    labels = np.zeros((3,200,200,16),'B')
    ego = np.array([np.cos(theta),np.sin(theta)])*8
    x,y = np.floor(ego*2+100).astype(int)
    labels[1,x,y,7] = 4
    mask = np.zeros((200,200), bool)
    report, area = oriented_exposure(labels,ego,mask,mask)
    assert report['first_overlap_s'] == 1 and area[x,y]
    gt = labels[1].copy()
    assert corridor_counts(labels[1],gt,ego,1)['event']=='tp'
    assert corridor_counts(labels[0],gt,ego,1)['event']=='fn'
    assert corridor_counts(labels[1],labels[0],ego,1)['event']=='fp'
    assert corridor_counts(labels[0],labels[0],ego,1)['event']=='tn'
    gt.fill(255)
    assert corridor_counts(labels[1],gt,ego,1)['event'] is None


def test_disjoint_calibration_scenes_and_val_leakage():
    train = [dict(scene=str(i)) for i in range(8)]
    splits = partition(train,[dict(scene='val')])
    assert list(map(len,splits.values())) == [4,2,2,1]
    with pytest.raises(ValueError):
        partition(train,train[:1])


def test_video_rejects_textureless_input_and_stale_pairs():
    video = VideoStream()
    blank = np.zeros((180,320,3),'B')
    assert np.isnan(video.update(blank,0)[0]).all()
    assert not video.update(blank,.1)[1]['verified']
    with pytest.raises(ValueError):
        video.update(blank,.1)
    assert not video.update(blank,3.)[1]['verified']


def test_global_image_translation_not_local_motion():
    rng = np.random.default_rng(81)
    gray = rng.integers(0,255,(180,320),dtype='B')
    registered, info = residual(gray,np.roll(gray,3,axis=1))
    assert info['verified']
    assert np.nanmedian(registered) < 8
    assert np.abs(gray.astype(float)-np.roll(gray,3,axis=1)).mean() > 50


@pytest.mark.parametrize('defect', ['missing','duplicate','count','none'])
def test_sensor_matrix_compares_matched_cases_only(tmp_path,defect):
    rows = [dict(config=c, scenario=s, miou_pct=m, median_latency_ms=10, frame_count=4)
            for c in ('CR','CL','CLR','ADAPTIVE_ENSEMBLE') for s,m in [('clean',23),('rain',17)]]
    if defect=='missing':
        rows.pop()
    if defect=='duplicate':
        rows.append(rows[0])
    if defect=='count':
        rows[0]['frame_count']=2
    path=tmp_path/'matrix.json'
    path.write_text(json.dumps(dict(results=rows)))
    if defect=='none':
        result=sensor_comparison(path)
        assert all(r['worst']==17 and r['scenario']=='rain' for r in result)
        assert result[-1]['latency'] is None
    else:
        with pytest.raises(ValueError):
            sensor_comparison(path)
