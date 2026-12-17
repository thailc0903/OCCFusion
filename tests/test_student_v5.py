import numpy as np
import torch

from tools.urban_lab.stream_model import StreamNet, anchored_loss
from tools.urban_lab.stream_flow import radar_velocity, depth_supported
from tools.urban_lab.student_report import scene_intervals


def test_paired_scene_delta():
    row = dict(before=dict(confusion_matrix=np.eye(17,dtype=int)),
               after=dict(confusion_matrix=np.eye(17,dtype=int)))
    row['after']['confusion_matrix'][6,6] = 0
    row['after']['confusion_matrix'][6,0] = 1
    ci = scene_intervals(dict(by_scene={'a':row},pooled=row),samples=20)
    assert np.all(ci[6]==-100) and np.all(ci[0]==-6.25) and not ci[7].any()


def test_spatial_head_train_roundtrip():
    torch.manual_seed(42)
    model = StreamNet().eval().requires_grad_(False)
    x = torch.randn(2,24,12,12)
    teacher = model(x)
    head = model.add_spatial_head()
    assert torch.equal(model(x),teacher)
    opt = torch.optim.Adam(head.parameters(),lr=.0005)
    y = torch.arange(teacher.numel()//17)%17
    for _ in range(3):
        opt.zero_grad()
        z,ref = model(x,return_base=True)
        assert torch.equal(ref,teacher)
        loss = anchored_loss(z,ref,y,spatial=True)
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in head.parameters())
        opt.step()
    saved = StreamNet(spatial=True).eval()
    saved.load_state_dict(model.state_dict())
    with torch.inference_mode():
        diff = (saved(x)-teacher).abs()
        assert torch.equal(saved(x),model(x))
        assert diff.amax((0,1,2,3)).nonzero().flatten().tolist()==[2,6,7]
        assert diff.max()<=1.00001


def test_repair_gradient_on_reachable_miss():
    z = torch.zeros(3,17,requires_grad=True)
    anchored_loss(z,z.detach(),torch.tensor([6,15,255]),spatial=True).backward()
    assert z.grad[0,6]<0 and z.grad[1,6]>0 and not z.grad[2].any()


def test_motion_guard_only_restores_fast_isolated_returns():
    x = np.zeros((24,200,200),np.float32)
    def vx(velocity,guard):
        x[18:20,100,100] = (1,velocity)
        return radar_velocity(x,True,True,weighted=True,adaptive=True,motion_guard=guard)[103,103,0]
    assert vx(.5,False)==0 and vx(.5,True)==10
    assert vx(.06,True)==0


def test_edge_guard_protects_sensor_hits_and_vrus():
    labels = np.zeros((1,5,5,16),np.uint8)
    labels[0,1,1,7] = 15
    labels[0,1,2,7:9] = 16
    support = np.full(labels.shape[:-1],4,np.uint8)
    mask = (labels>0).any(-1)
    def kept(edge):
        return depth_supported(labels,support,mask,guard=True,edge=edge)[0,1,1]
    assert kept(False) and not kept(True)
    support[0,1,2] = 10
    assert kept(True)
    support[0,1,2] = 4
    labels[0,1,2,7] = 6
    assert kept(True)
