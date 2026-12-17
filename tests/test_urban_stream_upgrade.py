import base64
import json

import cv2
import numpy as np
import pytest
import torch

from tools.urban_lab.algorithms import evidence_score, conservative_alerts
from tools.urban_lab.live import image, requested, ReplayLease
from tools.urban_lab.stream_model import teacher_targets, semantic_dice, calibrate_head, StreamNet
from tools.urban_lab.stream_flow import radar_velocity, bridge_heights
from tools.urban_lab.tracking import Tracker
from tools.urban_lab.video import ground_intersections
from tools.urban_lab.scene_eval import folds
from tools.urban_lab.stream_features import earlier_lidar


def test_active_lease_uses_elapsed_time(tmp_path,monkeypatch):
    import os
    path = tmp_path/'live.request'
    lease = ReplayLease(tmp_path)
    assert not lease.active()
    path.touch()
    os.utime(path,(100,100))
    clock = [100.,1.]
    monkeypatch.setattr('tools.urban_lab.live.time',lambda:clock[0])
    monkeypatch.setattr('tools.urban_lab.live.perf_counter',lambda:clock[1])
    assert lease.active()
    clock[:] = [120.,9.]
    assert lease.active()
    os.utime(path,(120,120))
    assert lease.active()
    clock[:] = [110.,16.]
    assert lease.active()
    clock[1] = 22.
    assert not lease.active()


def test_prior_sweeps_are_strictly_causal():
    records = {'a':dict(timestamp=150000,prev='b'),'b':dict(timestamp=50000,prev='c'),
               'c':dict(timestamp=49999,prev='')}
    current = dict(timestamp=200000,prev='a')
    assert [s['timestamp'] for _,s in earlier_lidar(current,records,3)] == [150000,50000]
    assert not list(earlier_lidar(current,records,0))
    records['a']['timestamp'] = current['timestamp']
    with pytest.raises(ValueError):
        list(earlier_lidar(current,records,2))
from tools.urban_lab.stream_model import mirror_input
from tools.urban_lab.stream_flow import rollout


def test_scene_holdout_is_disjoint():
    rows = [dict(scene=str(i//3),token=str(i)) for i in range(15)]
    a,b = folds(rows)
    assert set(a).isdisjoint(b)
    assert sorted(a+b) == sorted({r['scene'] for r in rows})
    with pytest.raises(ValueError):
        list(folds(rows+rows))


def test_mirror_radar_involution():
    x = torch.randn(1,24,5,6)
    y = mirror_input(x)
    torch.testing.assert_close(y[:,20],-x[:,20].flip(-1))
    torch.testing.assert_close(y[:,19],x[:,19].flip(-1))
    torch.testing.assert_close(mirror_input(y),x)


@pytest.mark.parametrize('seed',range(5))
def test_replay_last_horizon_matches_complete_rollout(seed):
    rng = np.random.default_rng(seed)
    grid = rng.integers(0,17,(200,200,16),dtype=np.uint8)
    features = rng.standard_normal((24,200,200),dtype=np.float32)
    features[18] = 1.
    all_maps,all_flows = rollout(grid,features,True,True)
    last,flows = rollout(grid,features,True,True,last_only=True)
    np.testing.assert_array_equal(last[0],all_maps[2])
    for a,b in zip(flows[0],all_flows[2]):
        np.testing.assert_array_equal(a,b)


def test_dice_ignore_unknown_and_absent_classes():
    logits = torch.full((3,17),-16.)
    logits[0,0] = logits[1,4] = logits[2,4] = 16
    logits.requires_grad_()
    loss = semantic_dice(logits,torch.tensor([0,4,255]))
    loss.backward()
    assert loss.item() < 1e-5 and not logits.grad[2].any()
    assert semantic_dice(logits,torch.tensor([255,0,255])).item()==0
    assert semantic_dice(logits,torch.tensor([4,0,255])).item()>.99


def test_calibration_is_per_height_and_class_only():
    model = StreamNet()
    old = model.head[-1].bias.detach().clone()
    calibrate_head(model,.6,.35)
    shift = (model.head[-1].bias.detach()-old).reshape(16,17)
    torch.testing.assert_close(shift[:,0],torch.full((16,),.6))
    torch.testing.assert_close(shift[:,4],torch.full((16,),.35))
    assert not shift[:,11:].count_nonzero()


def test_radar_consensus_and_boundaries():
    x = np.zeros((24,200,200),dtype=np.float32)
    x[18,0,0:2] = 1
    x[19,0,0:2] = .3
    v = radar_velocity(x,True)
    np.testing.assert_allclose(v[0,0],[6,0],atol=1e-5)
    assert not v[-1].any()
    x[19,0,1] = -.3
    assert not radar_velocity(x,True)[0,0].any()
    x[18:21,0,1] = 0
    assert radar_velocity(x,True)[0,0,0] == pytest.approx(3.)
    assert radar_velocity(x)[0,0,0] == pytest.approx(6.)


def test_consensus_extends_only_agreeing_measurements():
    x = np.zeros((24,200,200),dtype=np.float32)
    x[18,100,100:102] = 1
    x[19,100,100:102] = .3
    assert radar_velocity(x,True,True)[104,100,0] == pytest.approx(6.)
    assert not radar_velocity(x,True,True)[106,100].any()
    x[19,100,101] = -.3
    assert not radar_velocity(x,True,True)[104,100].any()
    x[18:21,100,101] = 0
    assert not radar_velocity(x,True,True)[104,100].any()


def test_bridge_is_non_destructive():
    y = np.array([[[4,0,4,0,7,0,0,7,15,0,15,4,11,4,0,0]]],np.uint8)
    before = y.copy()
    out = bridge_heights(y)
    np.testing.assert_array_equal(before,y)
    assert out[0,0,1]==4 and (out!=y).sum()==1


def test_ground_geometry():
    calibration = dict(K_320x180=[[100,0,160],[0,100,90],[0,0,1]],
                       ground_from_camera_m=[[1,0,0,0],[0,0,1,0],[0,-1,0,1.5],[0,0,0,1]])
    points = ground_intersections(calibration)
    assert np.isnan(points[:91]).all()
    np.testing.assert_allclose(points[105,170],[1,10])
    calibration['ground_from_camera_m'][2][3] = -1
    with pytest.raises(ValueError):
        ground_intersections(calibration)


def test_tracking_reconnect_and_expire():
    t = Tracker()
    car = dict(detection_name='car',detection_score=.9,translation=[1,0,0],velocity=[2,0])
    assert t.update(0,[car])[0]['id']==1
    assert t.update(.5,[])[0]['predicted_only']
    car['translation'][0] = 3
    assert t.update(1,[car])[0]['id']==1
    assert t.update(3,[car])[0]['id']==2
    with pytest.raises(ValueError):
        t.update(3,[])


def test_exclude_validation_teacher(tmp_path):
    path = tmp_path/'manifest.json'
    path.write_text(json.dumps(dict(windows=[dict(status='ready',history=[dict(sample_token='val')])])))
    with pytest.raises(ValueError,match='outside mini_train'):
        teacher_targets([dict(token='train')],path)


def test_live_expiry_and_projection(tmp_path,monkeypatch):
    assert not requested(tmp_path)
    lease = tmp_path/'live.request'
    lease.touch()
    assert requested(tmp_path)
    monkeypatch.setattr('tools.urban_lab.live.time',lambda:lease.stat().st_mtime+13)
    assert not requested(tmp_path)
    labels = np.zeros((200,200,16),np.uint8)
    labels[12,27,7] = 4
    png = cv2.imdecode(np.frombuffer(base64.b64decode(image(labels)),np.uint8),1)
    assert png.shape == (200,200,3)
    assert np.all(png[172,12] == [74,188,255])


@pytest.mark.parametrize('cls',[2,6,7,8])
def test_conservative_alerts(cls):
    labels = np.zeros((3,200,200,16),np.uint8)
    labels[0,0,0,5] = cls
    labels[0,199,0,5] = 15
    labels[1,50,50:52,5] = 16
    labels[2,100,100,5] = 15
    scores = evidence_score(labels,np.array([[.1,.1,0.]]))
    keep = conservative_alerts(labels,scores)
    assert keep[0,0,0] and not keep[0,199,0]
    assert keep[1].sum()==2 and keep[2,100,100]
    assert not (keep & (scores==0)).any()
