"""Regression tests for long simulations and fixed independent evaluation."""
import json
from types import SimpleNamespace
import shutil
import numpy as np
import cv2
import pytest

from tools.corruption.health_replay import fuse as baseline
from tools.corruption.health_v33 import marginal_counts, choose_bias, fuse
from tools.corruption.eval_health_v33 import partition
from tools.drone_stream.fusion import compile_carve, local_entropy, SHAPE
from tools.drone_stream.__main__ import preloaded
from tools.drone_stream.telemetry import decode
from tools.drone_soak_report import summarize


def test_flight_wraps_without_time_reset():
    args = SimpleNamespace(frames=18001,loss=0,seed=12,hz=10.)
    source = ('token',np.array([[0.,0.,0.,.1]]),np.zeros((1,3),'uint8'),np.empty((0,6)),0)
    for i,(t,lines,simulated) in enumerate(preloaded(source,args)):
        assert t==1000000+100000*i and simulated
        if i in (0,299,300,301,17999,18000):
            for line in lines:
                assert json.loads(line)['seq']==i
                if json.loads(line)['kind']!='car':
                    assert decode(line)[1:3]==(i,t)
    assert i==18000
    args.loss=.1
    with pytest.raises(ValueError):
        preloaded(source,args)
    args.frames=18002
    with pytest.raises(ValueError):
        preloaded(source,args)


@pytest.mark.skipif(not shutil.which('g++'),reason='Needs C++ compiler')
def test_simd_maps():
    native = compile_carve()
    import base64
    from tools.drone_stream.engine import GEOMETRY,SEMANTIC,GAIN,packed_map,png
    for n,header in [(3,GEOMETRY),(17,SEMANTIC),(2,GAIN)]:
        src = np.arange(40000,dtype=np.int32).reshape(200,200).astype('uint8')%n
        src[:,:20] = 0
        encoded = np.frombuffer(base64.b64decode(packed_map(native.pack,src,header)),np.uint8)
        palette = encoded[1:1+n*3].reshape(n,3)
        counts,idx = encoded[1+n*3:].reshape(-1,2).T
        pixels = palette[np.repeat(idx,counts.astype(int)+1)].reshape(200,200,3)
        expected = cv2.imdecode(np.frombuffer(base64.b64decode(png(src,header)),np.uint8),1)
        np.testing.assert_array_equal(pixels,expected[...,::-1])
    scratch = np.ones(SHAPE,'f')
    pts = np.array([[1.,1.,.3],[1.,2.,0.]])
    native(pts,[0,0,1],out=scratch)
    np.testing.assert_array_equal(scratch,native(pts,[0,0,1]))
    with pytest.raises(ValueError):
        native(pts,[0,0,1],out=scratch[1:])
    rng = np.random.default_rng(99)
    grid = rng.choice([-1.,0.,1.],SHAPE,p=[.07,.9,.03]).astype('f')
    ref = np.where(grid.max(-1)>0,2,grid.min(-1)<0)
    np.testing.assert_array_equal(native.project(grid),ref)
    teacher = rng.standard_normal(SHAPE).astype('f')
    for dt in (0,.3,1.7):
        scale = np.exp(-dt)
        expected = grid+.3*(teacher*scale)
        np.testing.assert_array_equal(native.prior_map(grid,teacher,scale),
                                      np.where(expected.max(-1)>0,2,expected.min(-1)<0))
    for n in [2,17,256]:
        labels = rng.integers(0,n,SHAPE,dtype='uint8')
        np.testing.assert_array_equal(native.project(labels),labels.max(-1))
    with pytest.raises(ValueError):
        native.integrate(grid,grid,grid,np.zeros(SHAPE[:2],'f'),.5,True)


@pytest.mark.skipif(not shutil.which('g++'),reason='Needs C++ compiler')
def test_native_health_matches_all_three_planes():
    from tools.drone_stream.fusion import health
    native = compile_carve()
    rng = np.random.default_rng(91)
    rgb = rng.integers(0,256,(180,320,3),dtype=np.uint8)
    projections = [np.array([[115,0,0,1600],[0,115,0,900],[0,0,0,10.]])]
    for n in (0,1,900,4000):
        cloud = rng.uniform(-60,60,(n,6))
        if n>=900:
            cloud[:50,:2] = 3
            cloud[50:55,:2] = [[-50,0],[50,0],[2,0],[10,0],[0,9.99]]
            cloud[50:55,2] = 0
        expected = health([rgb[...,::-1]],cloud[:,:4],cloud,projections)
        actual = health([rgb],cloud[:,:4],cloud,projections,rgb=True,point_health=native.point_health)
        for a,b in zip(expected,actual,strict=True):
            np.testing.assert_array_equal(a,b)
    with pytest.raises(ValueError):
        native.point_health(cloud,cloud)


@pytest.mark.parametrize('maximum',[1,2,8])
def test_entropy_table(maximum):
    bins = np.random.default_rng(17).integers(0,maximum,(180,320),dtype='uint8')
    entropy = np.zeros_like(bins,dtype='f')
    for k in range(8):
        p = cv2.blur((bins==k).astype('f'),(15,15))
        entropy -= p*np.log2(p.clip(1e-6))/3
    np.testing.assert_allclose(local_entropy(bins),entropy,atol=2e-7)


def test_partition_by_scene():
    old = [('A',0,'1','x')]
    assert partition([('A',2,'3','z'),('B',0,'4','y')],old)==['development','holdout']
    with pytest.raises(ValueError):
        partition([('C',1,'1','y')],old)


def test_fixed_rig_cache(tmp_path):
    from tools.drone_stream.engine import Engine
    engine = Engine(tmp_path)
    try:
        cloud = np.array([[1.,2.,.3]])
        original = engine.vehicle_rays(cloud,0.)
        assert engine.vehicle_rays(cloud.copy(),0.) is original
        cloud[0,1] += 1
        moved = engine.vehicle_rays(cloud,0.)
        assert not np.array_equal(original,moved)
        assert not np.array_equal(engine.vehicle_rays(cloud,1.),moved)
    finally:
        engine.close()


@pytest.mark.parametrize('n',[0,1,2000])
def test_health_scatter(n):
    from tools.drone_stream.fusion import health
    rng = np.random.default_rng(137)
    cloud = rng.uniform(-60,60,(n,6))
    cloud[:n//3,:2] = 3
    _,laser,doppler = health([],cloud,cloud)
    def total(values,k):
        grid = np.zeros((200,200),'f')
        ij = np.floor(cloud[:,:2]*2+100).astype(int)
        mask = ((ij>=0)&(ij<200)).all(1)
        np.add.at(grid,tuple(ij[mask].T),values[mask])
        return cv2.boxFilter(grid,-1,(k,k),normalize=False,borderType=cv2.BORDER_CONSTANT)
    count = total(np.ones(n),9)
    dist = np.linalg.norm(cloud[:,:2],axis=1)
    near = total((dist>=2)&(dist<10)&(cloud[:,2]>-.5),9)
    np.testing.assert_array_equal(laser,(count/(count+4))/(1+near/(count+1)))
    scores = []
    for k in (7,11):
        num = total(np.ones(n),k)
        mean2 = sum(total(v,k)**2 for v in cloud[:,3:5].T)
        power = total((cloud[:,3:5]**2).sum(1),k)
        scores.append((mean2+.05*num*num)/(num*power+.05*num*num+1e-5))
    np.testing.assert_array_equal(doppler,((scores[0]+scores[1])*.5).clip(0,1))


@pytest.mark.skipif(not shutil.which('g++'),reason='Needs C++ compiler')
def test_weighted_velocity(monkeypatch):
    from tools.urban_lab import stream_flow
    from tools.urban_lab.last_horizon import compile_forecast
    monkeypatch.setattr(stream_flow,'SLOW_FILL',True)
    monkeypatch.setattr(stream_flow,'EXTENDED',True)
    kernel = compile_forecast(all_steps=True)
    rng = np.random.default_rng(65)
    for n in (0,1,150,2000,40000):
        raster = np.zeros((24,200,200),'f')
        cells = rng.choice(40000,n,replace=False)
        x,y = np.divmod(cells,200)
        raster[18,x,y] = 1
        raster[19:21,x,y] = rng.uniform(-1,1,(2,n))
        expected = stream_flow.radar_velocity(raster,True,True,weighted=True,
                           adaptive=False,local=False,shrink=False,motion_guard=False)
        np.testing.assert_array_equal(kernel.velocity(raster),expected)


def test_margins_and_identity():
    rng = np.random.default_rng(45)
    x = [rng.normal(size=(10,11,4,17)).astype('f') for _ in range(3)]
    q = [rng.random((10,11)).astype('f') for _ in range(3)]
    np.testing.assert_array_equal(baseline(x,q),fuse(x,q,[0]*17))
    with pytest.raises(ValueError):
        fuse(x,q,[0]*16+[np.inf])
    truth = np.ones(x[0].shape[:-1],dtype='uint8')
    truth[0]=255
    curves = marginal_counts(x[0],truth)
    delta = choose_bias([[curves]*4]*6)
    assert delta[0]==0 and delta[1]>0 and not any(delta[2:])
    assert curves[1,0,0]==9*11*4


def test_strict_30_minutes():
    n = 18001
    data = dict(count=n,clock=dict(offset=50,error=.5),endClock=dict(offset=50.1,error=.5),
                summary=dict(monotonic_ms=150,frames=n,input_ticks=n,device='cuda'),origin=100,
                realtime=True,rows=[[i,120+100*i,165+100*i,4] for i in range(n)])
    result = summarize(data,'replay')
    assert result['passed_30min'] and len(result['minutes'])==30
    trace = [[i,115+100*i,118+100*i] for i in range(n)]
    assert summarize(data,'replay',render=trace)['timing']['commit_ms']['p95']==3
    assert not summarize(data,'replay',render=trace+trace[-1:])['strict']
    data['rows'][0][3] = 3
    assert not summarize(data,'replay')['strict']
    data['rows'][0][3] = 4
    data['rows'].append([18000,1801620,1801650,4])
    duplicate = summarize(data,'replay')
    assert not duplicate['strict'] and duplicate['duplicates']==[18000]
    assert duplicate['late']==0 and duplicate['maximum']==65 and duplicate['fps']==10
    data['rows'].pop()
    assert sum(v['shown'] for v in result['minutes'])==n
    data['rows'][600][2]+=35
    data['rows'][601][2]+=34.5
    result = summarize(data,'replay')
    assert not result['strict'] and result['late']==1 and result['uncertain']==1
    assert result['minutes'][1]['late']==1
    data['rows'].pop(600)
    assert summarize(data,'replay')['missing']==1
    with pytest.raises(ValueError):
        summarize(data,'ws')


def test_tensor_fusion():
    import torch
    from tools.corruption.health_v33 import fuse_cuda
    rng = np.random.default_rng(21)
    logits = [rng.normal(size=(7,12,4,17)).astype('float16') for _ in range(3)]
    quality = [rng.uniform(.55,.59,(7,12)).astype('f') for _ in range(3)]
    bias = [0]+[.6]*16
    expected = fuse(logits,quality,bias)
    for device in ['cpu']+(['cuda'] if torch.cuda.is_available() else []):
        np.testing.assert_array_equal(expected,fuse_cuda(logits,quality,bias,device))
