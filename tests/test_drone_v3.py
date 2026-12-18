import json

import numpy as np
import pytest
from tools.drone_stream.telemetry import CausalTelemetryRingBuffer, GravityAlignedGroundProjector, decode
from tools.drone_stream.simulation import flight
from tools.drone_stream.fusion import SHAPE, air_ground, carve, camera_lift, scatter_vfe, health
from tools.drone_stream.safety import calibrate, uncertainty, strata, Safety
from tools.drone_stream.engine import Engine, AsyncTeacher
from tools.drone_stream.__main__ import packet_groups
from tools.corruption.adverse_weather import spatial_sensor_health_ensemble
from tools.video_offline.metric_v3 import reconstruct, project


def row(k,t,**d):
    return json.dumps(dict(v=3,kind=k,seq=t,us=t,**d))


def pose(t,x=0):
    return row('pose',t,xyz=[x,0,10],xyzw=[0,0,0,1],gyro=[0,0,0])


def test_causal_and_deskew():
    b = CausalTelemetryRingBuffer()
    b.push(pose(100000))
    b.push(pose(200000,2))
    line = row('lidar',200000,points=[[0,0,-10,.6,-50000]])
    b.push(line)
    b.push(line)
    assert b.counters['rejected']==1 and b.anchor(160000) is None
    b.push(row('boxes',200000,boxes=[]))
    f = b.anchor(200000)
    assert f['boxes']==[]
    np.testing.assert_allclose(f['lidar'],[[1,0,0,.6]])
    with pytest.raises(ValueError):
        b.anchor(200000)
    assert b.anchor(350001) is None


@pytest.mark.parametrize('s',['{}',pose(-1),pose(2,np.nan),
    row('radar',1,points=[[0]*6+[1]]),row('car',1,points=[]),row('boxes',3,boxes=[1])])
def test_invalid(s):
    with pytest.raises(ValueError):
        decode(s)


def test_flight_and_watermark(tmp_path):
    pts = np.array([[1.,0,0,.5],[2.,1,0,.4]])
    source = ('demo',pts,np.ones((2,3),'uint8'),np.empty((0,6)),0.)
    lines = list(flight(source,5,0))
    assert lines==list(flight(source,5,0))
    assert [json.loads(lines[i][0])['xyz'][2] for i in (0,2,4)]==[10,40,10]
    assert sum(map(len,flight(source,25,.5)))<125
    assert list(packet_groups(['!',*lines[0],row('tick',1,simulated=True)]))==[(1,lines[0],True)]
    cam = json.loads(lines[0][1])
    cam['body_from_camera'][0][0] = -1
    with pytest.raises(ValueError):
        decode(json.dumps(cam))
    b = CausalTelemetryRingBuffer()
    for line in lines[0]:
        b.push(line)
    engine = Engine(tmp_path,simulation=True)
    try:
        result = engine.process(b.anchor(1000000))
        assert not result['downstream_allowed'] and result['tier']==0
        assert (tmp_path/'live.json').is_file()
    finally:
        engine.close()


def test_ground_ray_and_gain():
    cloud = np.random.default_rng(1).normal(size=(100,3))
    cloud[:,2] = .4
    g = GravityAlignedGroundProjector()
    assert g.update(cloud)==pytest.approx(.4)
    grid = carve(np.zeros((1,3)),[0,0,40])
    assert grid[100,100,3]>0 and grid[100,100,15]<0
    fused,gain,pct = air_ground(np.zeros_like(grid),grid)
    assert pct>0 and gain[100,100,3]
    assert not air_ground(grid,grid)[1].any()
    assert np.isfinite(fused).all()


def test_rgb_height_and_vfe():
    T = np.diag([1.,-1.,-1.,1.])
    T[2,3] = 10
    img = np.zeros((20,20,3),'uint8')
    img[...,0] = 255
    color,visible = camera_lift(img,np.array([[10,0,10],[0,10,10],[0,0,1]]),T,'cpu')
    assert color[0,100,100].min()>.99 and not color[1].any()
    assert visible[...,0].sum()>visible[...,-1].sum()
    v = scatter_vfe([[0,0,0,.3],[0,0,0,.8]],'cpu')
    assert v[100,100,3].item()==pytest.approx(.8)


def test_spatial_weights():
    assert all(not a.any() for a in health([],np.empty((0,4)),np.empty((0,6))))
    a = np.ones((2,2,1),'uint8')
    pred = dict(CL=(a,a*.8),CR=(2*a,a*.8))
    result,_ = spatial_sensor_health_ensemble(pred,health_weights=dict(CL=.5,CR=np.eye(2)))
    np.testing.assert_array_equal(result[...,0],1+np.eye(2))
    with pytest.raises(ValueError):
        spatial_sensor_health_ensemble(pred,health_weights=dict(CL=-1))


def test_streak_signal():
    from tools.drone_stream.fusion import streak_fraction, config_weights
    im = np.zeros((100,100,3),'uint8')
    assert streak_fraction([im])==0
    im[:,::10] = 255
    assert streak_fraction([im])>0
    w = config_weights(.5,.5,.5,1)
    assert all(np.isfinite(a) and a>0 for a in w.values())


def test_reused_packet_does_not_double_count(tmp_path):
    buf = CausalTelemetryRingBuffer()
    buf.push(pose(1))
    buf.push(row('lidar',1,points=[[0,0,-10,.5,0]]))
    engine = Engine(tmp_path)
    try:
        engine.process(buf.anchor(1))
        first = engine.memory.copy()
        engine.process(buf.anchor(100001))
        assert first.any()
        np.testing.assert_allclose(engine.memory,first*np.exp(-.1),rtol=1e-6)
    finally:
        engine.close()


def test_uncertainty():
    logits = np.eye(17)[[7]*20]*10
    regions = strata(np.zeros((20,3)),30)
    q = calibrate(logits,np.full(20,7),regions)
    assert q[2,3]<.01 and q[0,3]==1
    assert uncertainty(logits[None],regions,q)['jsd'] is None
    assert np.allclose(uncertainty(np.stack([logits]*2),regions,q)['jsd'],0)
    with pytest.raises(ValueError):
        calibrate(logits,np.full(20,17),regions)


def test_audit_no_mutation():
    labels = np.zeros((3,*SHAPE),'uint8')
    labels[:,100,100,3] = 7
    saved = labels.copy()
    speed = np.zeros((*labels.shape,3),'f')
    empty = np.zeros(SHAPE,'f')
    box = dict(detection_name='pedestrian',detection_score=.9,translation=[0,0,0],velocity=[0,0])
    result,confirmed,_ = Safety().check(labels,speed,speed,[box],1,np.zeros((1,3)),
        empty,empty,empty,drift=3,radar=np.array([[0,0,0,10,0,0]]))
    assert result['flags']['drift']==result['flags']['box_occ_radar']==1
    assert result['confirmed_subset'] and confirmed.sum()<=3 and result['tracks']
    np.testing.assert_array_equal(labels,saved)


def test_teacher_causal():
    teacher = AsyncTeacher(lambda f:(100,np.ones(SHAPE,'f')))
    try:
        assert teacher.update(dict(us=1)) is None
        teacher.job.result(timeout=5)
        assert teacher.update(dict(us=2)) is None
        assert teacher.update(dict(us=101)) is not None
        assert teacher.update(dict(us=3000000)) is None
    finally:
        teacher.pool.shutdown()


def test_offline():
    K = np.array([[40.,0,32],[0,40,32],[0,0,1]])
    pose0 = np.diag([1.,-1.,-1.,1.])
    pose0[2,3] = 20
    xyz,_ = project(np.array([[32,32],[34,32]]),K,pose0)
    np.testing.assert_allclose(xyz,[[0,0,0],[1,0,0]])
    frames = np.zeros((3,64,64,3),'uint8')
    masks = np.full(frames.shape[:3],11,'uint8')
    masks[:,22:30,30:34] = 7
    masks[:,35:40,38:43] = 4
    labels,_,g,flow,poses = reconstruct(frames,K,20,90,.1,masks,np.ones_like(masks))
    assert set(np.unique(labels))>={4,7,11} and len(g)==6
    assert flow.shape==(6,7) and not any(p['pnp'] for p in poses)
    json.dumps(g)
