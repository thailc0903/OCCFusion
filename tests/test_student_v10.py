import numpy as np
import torch
import pytest
from tools.urban_lab import stream_flow as flow
from tools.urban_lab.student_v10 import StreamNet, margin_loss


def test_residual_identity_and_reload():
    x = torch.randn(2,24,12,12)
    model = StreamNet(True,True).eval().requires_grad_(False)
    parent = model(x)
    head = model.add_refiner().eval()
    z,ref = model(x,True)
    assert torch.equal(parent,z) and torch.equal(ref,parent)
    head[-1].bias.data.fill_(5)
    z = model(x)
    diff = z-parent
    assert torch.allclose(diff[...,[2,6,7]],torch.full_like(diff[...,[2,6,7]],2.))
    assert torch.count_nonzero(diff[..., [i for i in range(17) if i not in (2,6,7)]])==0
    clone = StreamNet(True,True)
    clone.load_state_dict(model.state_dict())
    assert torch.allclose(clone.eval()(x),z)


def test_margin_direction_and_unknown():
    base = torch.zeros(3,17)
    z = base.clone().requires_grad_()
    margin_loss(z,base,torch.tensor([2,0,255])).backward()
    assert z.grad[0,2]<0 and z.grad[1,2]>0
    assert not z.grad[2].any()


def test_gap_needs_connected_agreement():
    labels = np.zeros((200,200,16),np.uint8)
    labels[8:13,10,6] = 4
    speed = np.zeros((200,200,2),np.float32)
    speed[[8,12],10,0] = 4
    raster = np.zeros((24,200,200),np.float32)
    def fill():
        return flow.fill_motion(labels,*map(np.array,([10],[10],[6])),speed,raster,True,True)[0,0]
    assert fill()==4
    labels[9,10,6]=2
    assert fill()==0
    labels[9,10,6]=4
    speed[8,10,0]=-4
    assert fill()==0
    speed[9:12:2,10,0]=3
    assert fill()==3
    raster[18,10,10]=1
    assert fill()==0


def test_thin_filter_keeps_vrus_and_hits(monkeypatch):
    monkeypatch.setattr(flow,'THIN_FILTER',True)
    labels = np.zeros((1,200,200,16),np.uint8)
    labels[0,0,:6,6]=[1,4,2,6,7,4]
    support = np.full(labels.shape[:-1],3)
    support[0,0,5]=10
    keep = flow.depth_supported(labels,support,support>0)
    assert keep[0,0,:6].tolist()==[False,False,True,True,True,True]


def test_compact_bias_reload():
    model = StreamNet(True,True).eval()
    state = model.state_dict()
    state['compact_bias'] = torch.tensor([[.5,.2,.1],[-.1,-.2,-.3]])
    state['return_bias'] = torch.tensor([.4,.5,.6])
    child = StreamNet(True,True).eval()
    child.load_state_dict(state)
    x = torch.zeros(1,24,12,12)
    x[0,8:10,4,5]=1
    with torch.no_grad():
        delta = child(x)-model(x)
    assert torch.allclose(delta[0,4,5,4,[2,6,7]],torch.tensor([.9,.7,.7]))
    assert torch.allclose(delta[0,0,0,0,[2,6,7]],state['compact_bias'][1])


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
def test_cuda_parity():
    pytest.importorskip('triton')
    from tools.urban_lab.fused_labels import mirror_max,update_vru
    z = torch.randn(2,200,200,16,17,device='cuda',dtype=torch.float16)
    d = torch.randn_like(z[...,:3]).contiguous()
    r = torch.randn_like(d)
    bonus = torch.randn_like(z[...,0,0]).contiguous()
    bias = torch.randn_like(d[...,0,:]).contiguous()
    actual = update_vru(z.clone(),d,bonus,bias,r)
    for i,label in enumerate((2,6,7)):
        z[...,label] += d[...,i]
        if i==2:
            z[...,label] += bonus[...,None]
        z[...,label] += bias[...,i,None]
        z[...,label] += r[...,i]
    assert torch.equal(z,actual)
    z[:,0] = 0
    expected = ((z[:1]+z[1:].flip(2))*.5).max(-1).indices.byte()
    assert torch.equal(expected,mirror_max(z))
