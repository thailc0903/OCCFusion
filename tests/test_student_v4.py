import numpy as np
import pytest
import torch

from tools.urban_lab.stream_model import anchored_loss, isolate_vru_head, StreamNet
from tools.urban_lab.stream_flow import radar_velocity


@pytest.mark.parametrize('label',[2,6,7])
def test_reference_recovery_without_absent_class_pressure(label):
    ref = torch.zeros(3,17,requires_grad=True)
    z = torch.zeros_like(ref,requires_grad=True)
    loss = anchored_loss(z,ref,torch.tensor([label,15,255]))
    loss.backward()
    assert z.grad[0,label]<0 and z.grad[1,label]>0
    assert torch.count_nonzero(z.grad)==2 and ref.grad is None


def test_anchor_penalizes_dropping_correct_positive():
    ref = torch.zeros(2,17)
    ref[0,6] = 2
    new = ref.clone()
    new[0,6] = -1
    y = torch.tensor([6,15])
    assert anchored_loss(new,ref,y)>anchored_loss(ref,ref,y)
    assert anchored_loss(new,ref,torch.full_like(y,255))==0


def test_selective_step_finite():
    net = StreamNet()
    head = isolate_vru_head(net)
    data = torch.randn(2,24,8,8)
    ref = net(data).detach()
    optimizer = torch.optim.Adam(head.parameters(),lr=.00018)
    for _ in range(2):
        optimizer.zero_grad()
        z = net(data)
        loss = anchored_loss(z,ref,torch.arange(z.numel()//17)%17)
        loss.backward()
        assert torch.isfinite(head.weight.grad).all()
        optimizer.step()
    assert not torch.equal(ref,net(data))


def test_adaptive_radar_preserves_consensus_only_for_coherent_movers():
    x = np.zeros((24,200,200),np.float32)
    def speed(weighted,adaptive):
        return radar_velocity(x,True,True,weighted=weighted,adaptive=adaptive)[100,100,0]
    x[18:20,100,100] = [1,.5]
    x[18:20,100,103] = [1,.4]
    assert speed(True,True)==speed(False,False)!=speed(True,False)
    x[19,100,103] = -.5
    assert speed(True,True)==speed(True,False)>0
    with pytest.raises(ValueError):
        speed(False,True)
