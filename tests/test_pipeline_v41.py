import numpy as np
import pytest
import torch

from tools.urban_lab.gru_v41 import sequences
from tools.urban_lab.residual_v4 import MicroGRU,apply_residual,relative_velocity
from tools.urban_lab.review_v41 import coherent,masks
from tools.drone_stream import fec_v4 as fec


def test_parallel_perpendicular_and_gap():
    v = np.array([[10,0],[0,10],[0,0]],'f')
    d = np.full_like(v,2)
    out = apply_residual(v,d,1)
    np.testing.assert_allclose(out,[[12,1],[-1,12],[0,0]])
    np.testing.assert_allclose(relative_velocity(torch.from_numpy(v),torch.from_numpy(d)),out)
    np.testing.assert_array_equal(apply_residual(v,d,0),v)
    for gain in (-1,1.01,np.nan):
        with pytest.raises(ValueError):
            apply_residual(v,d,gain)
    with pytest.raises(ValueError):
        apply_residual(v,d*np.nan,1)


def test_training_and_stream_features_match():
    model = MicroGRU()
    torch.nn.init.normal_(model.out.weight)
    features = torch.randn(1,48,16,16)
    h = torch.zeros(1,8,4,4)
    a,b = model(features,h)
    c,d = model.pooled(torch.nn.functional.avg_pool2d(features,4),h)
    torch.testing.assert_close(a,c)
    torch.testing.assert_close(b,d)
    assert a.abs().max()<=2 and b.abs().max()<=1
    assert not torch.equal(model(features,b)[0],a)


def test_native_correction_identical(monkeypatch):
    from tools.urban_lab import last_horizon
    for name in ('EXTENDED','SLOW_FILL'):
        monkeypatch.setattr(last_horizon.flow,name,True)
    correct = last_horizon.compile_forecast(all_steps=True).relative
    rng = np.random.default_rng(41)
    speed = rng.standard_normal((200,200,2),dtype='f')
    delta = rng.uniform(-2,2,speed.shape).astype('f')
    for gain in (0,.25,1):
        np.testing.assert_array_equal(correct(speed,delta,gain),apply_residual(speed,delta,gain))
    delta[0,0,0] = np.nan
    with pytest.raises(ValueError):
        correct(speed,delta,1)


def test_reset_at_scene_or_gap():
    rows = [dict(scene=s,anchor_timestamp_us=t) for s,t in [('a',0),('b',1),('a',500000),('a',1500000)]]
    assert [len(s) for s in sequences(rows)]==[2,1,1]


def test_review_protects_vru_and_returns():
    a = np.zeros((3,200,200,16),np.uint8)
    a[:,100:106,100,9] = [2,6,7,8,4,4]
    points = np.array([[2.,0.,0.]])
    np.testing.assert_array_equal(coherent(a,points)[0,100:106,100],[1,1,1,1,1,0])
    outputs = masks(a,a,a,points)
    for m in outputs.values():
        assert m[:,:,:,9][:,100:105,100].all()
        assert not (m & ~outputs['witness']).any()
    assert not outputs['vertical'][:,105,100].any()


def test_interleaved_burst_and_corrupt_payload(monkeypatch):
    monkeypatch.setattr(fec,'LANES',32)
    raw = bytes(range(256))*200
    packets,previous = fec.encode(raw,0)
    assert fec.decode(packets[32:])[0]==raw
    packets,_ = fec.encode(raw,1,previous)
    bad = packets[0][:-1]+bytes([packets[0][-1]^1])
    assert fec.unpack(bad) is None
    assert fec.decode([bad]+packets[1:],previous)[0]==raw
    assert fec.decode([],previous) is None
