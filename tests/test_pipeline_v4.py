import json
import numpy as np
import pytest
import torch
from tools.corruption.temporal_v4 import History,warp
from tools.corruption.health_v4 import SectorHealth,evidence
from tools.drone_stream.fec_v4 import encode,decode,pack_sensor,SIZE
from tools.drone_stream.grid_v4 import RollingGrid
from tools.drone_stream.capture import chroma
from tools.drone_stream.telemetry import decode as parse
from tools.urban_lab.flow_v4 import ctrv,tangent,Matcher
from tools.urban_lab.risk_v4 import crc,temporal_guard,jsd_binary
from tools.urban_lab.oem_v4 import pareto
from tools.video_offline.metric_v4 import trajectory
from web.backend.app.drone_review_v4 import evidence as review


@pytest.mark.parametrize('start',range(16))
def test_udp_burst(start):
    payload = np.random.default_rng(9).bytes(31*SIZE+5)
    _,old = encode(payload[::-1],0)
    wire,_ = encode(payload,1,old)
    assert all(len(p)<=1200 for p in wire)
    assert decode(wire[:start]+wire[start+3:],old)[0]==payload
    assert decode([v for i,v in enumerate(wire) if i not in (start,start+12)],old)[0]==payload
    assert decode(wire[30:],old) is None


def test_centimetres():
    line = json.dumps(dict(v=3,seq=0,us=1,kind='lidar',points=[[12.345,-3.456,.82,.5,-3]]))
    np.testing.assert_allclose(parse(pack_sensor(line))[-1],parse(line)[-1],atol=.00501)


@pytest.mark.parametrize('move',[(1,0),(-2,0),(2,-3),(12,0),(-21,19)])
def test_grid(move):
    g = RollingGrid((8,8,2))
    g.data[4,4] = 3
    g.shift(np.asarray(move)*.5)
    a = g.view()
    if max(map(abs,move))<4:
        assert a[4-move[0],4-move[1],0]==3
    else:
        assert not a.any()
    g.commit(a)
    np.testing.assert_array_equal(g.view(),a)


def test_chroma_gate():
    rgb = torch.rand(3,4,4,3)
    args = (rgb.mean(-1),rgb,torch.ones(4,4,3),torch.tensor([0.,0.,12.]),torch.arange(4),torch.arange(4))
    assert not chroma(*args,torch.zeros(4)).any()
    assert chroma(*args,torch.ones(4))[2:].min()>0


def test_temporal():
    T = np.eye(4)
    U = T.copy()
    U[0,3] = .5
    z = np.zeros((8,8,2,3),'f')
    z[5,2,0,1]=1
    assert warp(z,T,U,.1)[0][4,2,0,1]==1
    h = History()
    h.update(z,T,0,'a')
    assert h.update(z*0,U,100000,'a')[4,2,0,1]>0
    assert not h.update(z*0,U,200000,'b').any()
    with pytest.raises(ValueError):
        h.update(z,U,200000,'b')


def test_health_sector():
    z = np.zeros((3,10,10,1,17),'f')
    z[0,...,3]=2
    q = np.ones((3,10,10),'f')*.5
    def run(cameras):
        return evidence(z,q,SectorHealth((10,10)),'a',0,cameras,'cpu')
    a,jsd = run([1]*6)
    b,_ = run([0,1,1,1,1,1])
    assert b[9,5,0,3]<a[9,5,0,3] and jsd.min()>0
    np.testing.assert_array_equal(a[0],b[0])


def test_motion():
    np.testing.assert_allclose(ctrv(np.zeros(2),np.array([1,0]),0,2),[2,0])
    assert tangent(np.array([2.,0.]),np.array([0.,2.]),np.array([10.,0.]))[0]==2
    matcher = Matcher()
    for i in range(4):
        grid = np.zeros((200,200,16),'uint8')
        grid[120:124,99+i:102+i,3]=4
        speed,gauss = matcher.update(grid,np.zeros((200,200,2)),np.eye(4),i*.5)
    assert speed[...,1].max()>0 and len(gauss)==1


def test_guard_and_review():
    obs = np.zeros((30,30),bool)
    obs[10:14,10:14]=1
    free = np.ones_like(obs)
    assert temporal_guard(~free,obs,(free,free),free)==16
    assert temporal_guard(~free,obs,(free,free),~free)==0
    assert jsd_binary(np.zeros(3),np.ones(3)).min()>.6
    assert crc([[.9,.0]]*9,.1)==1
    assert crc([[0.]]*3,.1) is None
    report = b'{"analysis_only_no_vehicle_control":true,"downstream_allowed":false}'
    claims = [dict(guard='flicker',us=t,count=16) for t in [1,2]]
    result = review(dict(us=1,flicker=16),report,claims)
    assert [r['observation'] for r in result['claims']]==['verified_by_physics_guard','unverified_hypothesis']
    assert all(r['causality']=='unverified_hypothesis' for r in result['claims'])


def test_offline_hold():
    frames = [np.zeros((180,320,3),np.uint8)]*3
    poses,methods = trajectory(frames,np.eye(3),1.5,0)
    assert methods==['anchor','hold','hold']
    np.testing.assert_allclose(poses[0][0],poses[-1][0])


def test_pareto():
    row = dict(miou=20,latency=3,vram=4,drop=5,sensors=2)
    assert [r['pareto'] for r in pareto([row,dict(row,latency=4)])]==[True,False]


def test_gru_starts_as_identity():
    from tools.urban_lab.residual_v4 import MicroGRU
    head = MicroGRU()
    out,state = head(torch.rand(1,48,16,16),torch.zeros(1,8,4,4))
    assert state.shape==(1,8,4,4) and out.shape==(1,2,16,16) and not out.any()


def test_dynamic_warp_only_moves_traffic():
    from tools.corruption.temporal_v4 import merge_teacher
    T = np.eye(4)
    z = np.zeros((10,10,2,17),'f')
    z[3,3,0,4] = 3
    z[6,7,0,11] = 4
    v = np.zeros((10,10,2),'f')
    v[...,0] = 1
    p = merge_teacher(z*0,z,T,T,.5,v)
    assert p[4,3,0,4]>0 and p[3,3,0,4]==0
    assert p[6,7,0,11]>0 and p[7,7,0,11]==0
    with pytest.raises(ValueError):
        merge_teacher(z,z,T,T,2,v)
