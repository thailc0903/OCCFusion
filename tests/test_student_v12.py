import shutil
import numpy as np
import pytest
import torch

from tools.urban_lab import stream_flow as flow
from tools.urban_lab.last_horizon import compile_forecast
from tools.urban_lab.student_v12 import precision_loss


def test_precision_gradients():
    z = torch.zeros((3,17),requires_grad=True)
    loss = precision_loss(z,z.detach(),torch.tensor([6,0,255]))
    loss.backward()
    assert torch.isfinite(loss)
    assert z.grad[0,6]<0 and z.grad[1,6]>0 and not z.grad[2].any()


def test_margin_requires_lidar_and_adjacent_forecasts():
    labels = np.zeros((3,200,200,16),np.uint8)
    keep = np.ones((3,200,200),bool)
    labels[:,99:101,99,8:10]=4
    points = np.array([[-.25,-.25,-.25]])
    assert flow.persistent_margin(labels,keep,points)[:,100,100,9].tolist()==[False,True,True]
    assert not flow.persistent_margin(labels,keep,np.empty((0,3))).any()
    keep[1]=False
    assert not flow.persistent_margin(labels,keep,points).any()
    labels[:,99:101,100,8:10]=4
    assert flow.persistent_margin(labels,keep,points)[0,100,100,9]


def test_native_guards(monkeypatch):
    monkeypatch.setattr(flow,'PROPAGATE',False)
    with pytest.raises(ValueError):
        compile_forecast()


@pytest.mark.skipif(not shutil.which('g++'),reason='requires WSL compiler')
def test_native_matches_numpy(monkeypatch):
    for name in ('PROPAGATE','EXTENDED','DIAGONAL','SLOW_FILL'):
        monkeypatch.setattr(flow,name,True)
    run = compile_forecast()
    rng = np.random.default_rng(43)
    a = rng.integers(0,17,(200,200,16),dtype=np.uint8)
    a[rng.random(a.shape)<.95]=0
    speed = rng.integers(-6,7,(200,200,2)).astype('f')*.5
    speed[::2] = 0
    raster = np.zeros((24,200,200),np.float32)
    raster[18,::5]=1
    # Explicit boundary and conflicting projection into a dynamic column.
    a[0:4,0,9]=[4,6,4,7]
    speed[:4,0]=[[1,0],[0,0],[-1,0],[0,0]]
    a[100:105,100,9]=4
    speed[100:105,100]=[[2,0],[0,0],[0,0],[0,0],[2,0]]
    with monkeypatch.context() as m:
        # Imported default for extended is captured at module load.
        original = flow.fill_motion
        m.setattr(flow,'fill_motion',lambda *args:original(*args,extended=True))
        expected = flow.rollout(a,raster,speed=speed,propagate=True,diagonal=True,last_only=True)[0][-1]
    np.testing.assert_array_equal(run(a,raster,speed),expected)
    with pytest.raises(ValueError):
        run(a,raster,speed*np.nan)
