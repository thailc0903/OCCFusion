import json
import shutil
import numpy as np
import pytest
import torch

from tools.corruption.health_replay import pool,fuse
from tools.drone_stream.engine import columns
from tools.drone_stream.fusion import SHAPE, camera_lift, scatter_vfe
from tools.drone_stream.telemetry import CausalTelemetryRingBuffer


def test_reduction():
    labels = np.random.default_rng(2).integers(0,17,size=SHAPE,dtype='uint8')
    np.testing.assert_array_equal(columns(labels),labels.max(-1))


@pytest.mark.skipif(not shutil.which('g++'),reason='requires g++')
def test_native_rollout(monkeypatch):
    from tools.urban_lab import stream_flow as flow
    from tools.urban_lab.last_horizon import compile_forecast
    monkeypatch.setattr(flow,'EXTENDED',True)
    monkeypatch.setattr(flow,'SLOW_FILL',True)
    monkeypatch.setattr(flow,'PROPAGATE',True)
    monkeypatch.setattr(flow,'DIAGONAL',True)
    # Explicitly select the extended fill even if default env was disabled on import.
    from functools import partial
    monkeypatch.setattr(flow,'fill_motion',partial(flow.fill_motion,extended=True))
    rng = np.random.default_rng(81)
    labels = np.zeros(SHAPE,'uint8')
    labels[::2,:,:4] = rng.integers(0,17,(100,200,4),dtype='uint8')
    labels[40:60,40:60,3:6] = 7
    speed = rng.uniform(-8,8,(200,200,2)).astype('f')
    speed[::3] = 0
    raster = np.zeros((24,200,200),'f')
    expected,flows = flow.rollout(labels,raster,speed=speed,propagate=True,diagonal=True)
    out,fields = compile_forecast(all_steps=True)(labels,raster,speed)
    np.testing.assert_array_equal(out,expected)
    np.testing.assert_array_equal(compile_forecast()(labels,raster,speed),expected[-1])
    for (i,v),(j,w) in zip(fields,flows):
        np.testing.assert_array_equal(i,j)
        np.testing.assert_allclose(v,w,atol=1e-6)


@pytest.mark.skipif(not shutil.which('g++'),reason='native acceleration requires g++')
def test_native_matches_reference():
    from tools.drone_stream.fusion import carve,compile_carve
    native = compile_carve()
    rng = np.random.default_rng(7)
    for n in (0,1,900):
        points = rng.uniform([-80,-80,-2],[80,80,10],size=(n,3))
        for start in ([0,0,40],rng.normal(size=(n,3))):
            np.testing.assert_array_equal(native(points,start),carve(points,start))


def test_shared_pose():
    buffer = CausalTelemetryRingBuffer()
    for kind,fields in [('pose',dict(xyz=[1,2,20],xyzw=[0,0,0,1],gyro=[0,0,0])),
                        ('lidar',dict(points=[[1,2,-20,.1,0],[0,1,-20,.2,0]])),
                        ('radar',dict(points=[[1,2,-20,2,3,0,0],[1,0,-20,0,0,0,0]]))]:
        buffer.push(json.dumps(dict(v=3,us=10,seq=0,kind=kind,**fields)))
    packet = buffer.anchor(10)
    np.testing.assert_allclose(packet['lidar_origins'],[[1,2,20]]*2)
    np.testing.assert_allclose(packet['lidar'][:,:3],[[2,4,0],[1,3,0]])
    np.testing.assert_allclose(packet['radar'][0],[2,4,0,2,3,0])


def test_fusion_invariants():
    rng = np.random.default_rng(4)
    scores = [rng.normal(size=(4,3,2,17)).astype('f') for _ in range(3)]
    quality = [rng.random((4,3)) for _ in range(3)]
    out = pool(scores,quality)
    np.testing.assert_allclose(out.sum(-1),1,atol=1e-6)
    np.testing.assert_allclose(pool([x+3 for x in scores],quality),out,atol=1e-6)
    assert fuse(scores,quality).shape==(4,3,2)
    with pytest.raises(ValueError):
        pool(scores[:2],quality)
    quality[2][0,0] = np.nan
    with pytest.raises(ValueError):
        pool(scores,quality)


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires CUDA capture')
@torch.inference_mode()
def test_capture_matches_eager():
    from tools.drone_stream.capture import LiftGraph
    rng = np.random.default_rng(2)
    model = LiftGraph(np.zeros((200,200),'f'))
    raster = np.zeros((24,200,200),'f')
    im = rng.integers(0,256,size=(180,320,3),dtype='uint8')
    T = np.diag([1.,-1.,-1.,1.])
    T[2,3] = 15.
    camera = im,np.array([[115.,0,160],[0,115,90],[0,0,1]]),T
    points = rng.random((1024,4))
    points[:,:3] = points[:,:3]*[90,90,7]-[45,45,1]
    v = scatter_vfe(points,'cuda')
    rgb,visible = camera_lift(*camera,'cuda')
    weights = visible*(v+.05)
    expected = (rgb*weights).sum(-1)/weights.sum(-1).clamp_min(.001)
    actual = model.run(points,camera,raster,False)[0]
    torch.testing.assert_close(actual[21],(expected*model.luma).sum(0))
    torch.testing.assert_close(actual[16],v.amax(-1))
    assert not model.run(points[:0],None,raster,False).any()
