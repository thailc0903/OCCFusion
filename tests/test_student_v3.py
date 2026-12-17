import numpy as np
import torch
from tools.urban_lab.stream_model import StreamNet, isolate_vru_head, selective_loss
from tools.urban_lab.stream_flow import depth_supported, rollout, radar_velocity


def test_only_vru_rows_change():
    model = StreamNet()
    head = isolate_vru_head(model)
    base = {k:v.clone() for k,v in model.state_dict().items()}
    opt = torch.optim.Adam(head.parameters(),lr=.00045)
    z = model(torch.randn(2,24,8,8))
    selective_loss(z,torch.arange(z.numel()//17)%17).backward()
    opt.step()
    for key,v in model.state_dict().items():
        if key.startswith('head.2.'):
            changed = (v!=base[key]).reshape(16,17,-1).any(2).any(0)
            assert changed.nonzero().flatten().tolist()==[2,6,7]
        else:
            assert torch.equal(v,base[key])


def test_target_and_confuser_gradients():
    z = torch.zeros(3,17,requires_grad=True)
    selective_loss(z,torch.tensor([7,15,255])).backward()
    assert z.grad[0,7]<0 and z.grad[1,7]>0 and not z.grad[2].any()
    assert torch.isfinite(z.grad).all()


def test_guard_preserves_edges_without_crossing_horizons():
    labels = np.zeros((2,4,4,16),np.uint8)
    labels[:,1,1,7] = 15
    labels[0,1,2,7] = 7
    support = np.full(labels.shape[:-1],2,np.uint8)
    retain = np.zeros_like(support,bool)
    retain[:,1,1] = True
    out = depth_supported(labels,support,retain,guard=True)
    assert out.sum()==1 and out[0,1,1]


def test_live_radar_overlap_matches_serial():
    x = np.zeros((24,200,200),np.float32)
    x[18:20,100,100] = [1,.5]
    labels = np.zeros((200,200,16),np.uint8)
    labels[100,100,7] = 4
    speed = radar_velocity(x,True,True)
    expected = rollout(labels,x,True,True)[0][-1]
    actual = rollout(labels,x,True,True,last_only=True,speed=speed)[0][-1]
    assert np.array_equal(expected,actual) and actual[130,100,7]==4
