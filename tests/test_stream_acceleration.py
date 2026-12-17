"""CPU checks of CUDA input packing, projection, alert evidence and stream contracts."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.online_stream.fast_occfusion_runtime import pack_voxels, projection_csr
from tools.urban_lab.algorithms import choose_threshold, evidence_score
from tools.urban_lab.stream_features import RADAR, causal_sample, lidar_features, radar_returns
from tools.urban_lab.stream_model import StreamNet
from tools.urban_lab.stream_flow import dense_flow, rollout


@pytest.mark.parametrize('count',[1,2,5,34,35,36,100,500])
@pytest.mark.parametrize('width,centered',[(4,3),(5,3),(6,5)])
def test_exact_packing(count,width,centered):
    rng = np.random.default_rng(count)
    pts = torch.from_numpy(rng.standard_normal((count,width)).astype('f'))
    xyz = torch.from_numpy(rng.integers(-1,1,(count,3),dtype='i'))
    keys, packed = pack_voxels(pts,xyz,centered)
    expected = torch.unique(xyz[:,[2,0,1]],dim=0)
    assert torch.equal(keys, expected)
    for i,key in enumerate(keys):
        group = pts[(xyz[:,[2,0,1]]==key).all(dim=1)][:35]
        assert torch.equal(packed[i,:len(group),:width],group)
        torch.testing.assert_close(packed[i,:len(group),width:],group[:,:centered]-group[:,:centered].mean(0))
        assert not packed[i,len(group):].any()


@pytest.mark.parametrize('chunk',[1,2,8,50])
@pytest.mark.parametrize('scale',[1,2,4])
def test_chunked_projection_matches_scalar_loop(chunk,scale):
    rng=np.random.default_rng(12)
    values=rng.integers(-2,9,(3,3,4,6,4)).astype('f')
    values[...,3]=1
    values[...,2]=rng.choice([-1,1,2],size=values.shape[:-1])
    meta=dict(lidar2img=[np.eye(4),np.eye(4)],img_shape=(8,8))
    meta['lidar2img'][1][0,3]=2
    layer=SimpleNamespace(coord=torch.from_numpy(values),num_cams=None,ds_rate=scale)
    dim=8//scale
    a,b,da,db,order=projection_csr(layer,torch.empty((2,1,dim,dim)),meta,chunk)
    assert order.tolist()==[0,1]
    target=np.zeros((2*dim*dim,36),dtype='f')
    for col,points in enumerate(values.reshape(-1,6,4)):
        for c,matrix in enumerate(meta['lidar2img']):
            for p in points:
                u,v,d,_=matrix@p
                if d>0 and 0<=u/d<=7 and 0<=v/d<=7:
                    row=c*dim*dim+int(v/d//scale)*dim+int(u/d//scale)
                    if row:
                        target[row,col]=1
    for sparse,div,expected in [(a,da,target),(b,db,target.reshape(len(target),9,4).max(2))]:
        np.testing.assert_array_equal(sparse.to_sparse_csr().to_dense().numpy(),expected)
        np.testing.assert_array_equal(div.numpy(),np.maximum(expected.sum(0),1))
        feat=torch.ones((3,len(target)))
        torch.testing.assert_close(torch.sparse.mm(feat,sparse),feat@torch.from_numpy(expected))


@pytest.mark.parametrize('label',[2,6,7,8])
def test_protect_vulnerable_and_cones(label):
    y=np.zeros((1,200,200,16),'B')
    y[0,10,10,6]=label
    s=evidence_score(y,None)
    assert s.max()==10 and (s>0).sum()==1


def test_local_support_no_wrap_and_lidar():
    y=np.zeros((1,200,200,16),'B')
    y[0,0,0,6]=y[0,-1,0,6]=4
    y[0,99,99,6]=4
    y[0,100,100,8:10]=15
    s=evidence_score(y,np.array([[-.25,-.25,-.4]]))
    assert s[0,0,0]==s[0,-1,0]==1
    assert s[0,99,99]==s[0,100,100]==10
    assert (s>0).sum()==4


def test_training_recall_constraint():
    assert choose_threshold([])['threshold']==1
    samples=[(10,True)]*97+[(1,True)]*3+[(1,False)]*40
    assert choose_threshold(samples)['threshold']==1
    assert choose_threshold(samples[0:98]+samples[100:])['threshold']==2


@pytest.mark.parametrize('age,expected',[(0,True),(150000,True),(150001,False),(-1,False)])
def test_time_cutoff(age,expected):
    old=dict(timestamp=200000-age,prev='')
    new=dict(timestamp=300000,prev='old')
    assert (causal_sample(new,{'old':old},200000) is old)==expected


def test_radar_pcd_padding_and_filtering():
    r=np.zeros(2,dtype=RADAR)
    r['f11']=3
    r['f14'][0]=1
    r['f8'][1]=7
    header=b'PCD\nSIZE 4 4 4 1 2 4 4 4 4 4 1 1 1 1 1 1 1 1\nPOINTS 2\nDATA binary\n'
    assert radar_returns(header+r.tobytes()+b'extra padding').tolist()==[[0.,0.,0.,7.,0.]]
    with pytest.raises(ValueError):
        radar_returns(header+r[:1].tobytes())


def test_stream_network_and_axis_order():
    f=lidar_features(np.array([[0.,.5,0.,255.],[-50,-50,-5,0],[50,49,0,0]],'f'))
    assert f[10,100,101]==f[16,100,101]==f[0,0,0]==1
    assert f[:16].sum()==2
    with torch.no_grad():
        out=StreamNet().eval()(torch.from_numpy(f[None,:,:20,:24]))
    assert out.shape==(1,20,24,16,17) and torch.isfinite(out).all()


@pytest.mark.parametrize('speed',[-3.,0.,2.])
@pytest.mark.parametrize('label',[1,2,4,7,11,15])
def test_radar_advects_only_supported_dynamic_labels(label,speed):
    labels=np.zeros((200,200,16),'B')
    labels[100,100,8]=labels[30,30,8]=label
    radar=np.zeros((24,200,200),'f')
    radar[18:20,100,100]=[1,speed/20]
    forecast,vectors=rollout(labels,radar)
    flow=dense_flow(vectors)
    for h in range(3):
        velocity=speed if label in (2,4,7) else 0.
        x=100+int((h+1)*velocity)
        assert forecast[h,x,100,8]==forecast[h,30,30,8]==label
        assert np.count_nonzero(forecast[h])==2 and labels[100,100,8]==label
        assert flow[h,x,100,8,0]==pytest.approx(velocity)
        assert not flow[h,30,30,8].any()


def test_moving_voxels_do_not_erase_static_structure_or_wrap():
    y=np.zeros((200,200,16),'B')
    y[0,100,8]=y[100,100,8]=4
    y[98,100,8]=15
    radar=np.zeros((24,200,200),'f')
    radar[18,[0,100],100]=1
    radar[19,[0,100],100]=-.1
    forecast,_=rollout(y,radar)
    assert (forecast[:,98,100,8]==15).all()
    assert not forecast[:,190:].any()


def test_double_precision_radar_returns_fp32():
    pts=torch.tensor([[.1,.2,.3,-.8,.7,10.01]],dtype=torch.float64)
    _,feats=pack_voxels(pts,torch.zeros((1,3),dtype=torch.int),5)
    assert feats.dtype==torch.float32 and torch.equal(feats[0,0,:6],pts[0].float())
