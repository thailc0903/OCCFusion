import numpy as np
import torch
from tools.urban_lab.audit import corridor_counts
from tools.urban_lab.student_v11 import overlap_loss
from tools.urban_lab.stream_flow import vehicle_margin
from tools.urban_lab import stream_flow


def test_margin_requires_four_supported_vehicle_columns():
    labels = np.zeros((3,200,200,16),np.uint8)
    valid = np.ones(labels.shape[:-1],bool)
    labels[0,99:102,99,8:10] = 4
    assert not vehicle_margin(labels,valid).any()
    labels[0,99,100,8:10] = 4
    m = vehicle_margin(labels,valid)
    assert m[0,100,100,9] and not m[1:].any() and not m[...,12:].any()
    valid[0,99,100] = False
    assert not vehicle_margin(labels,valid).any()
    labels[labels==4] = 7
    assert not vehicle_margin(labels,~np.zeros_like(valid)).any()


def test_corridor_extra_keeps_raw_and_known_mask():
    p = np.zeros((200,200,16),np.uint8)
    g = p.copy()
    e = np.zeros_like(p,bool)
    e[100,100,9] = True
    g[100,100,9] = 4
    for gt,event,priority in [(4,'fn','tp'),(0,'tn','fp'),(255,'tn','tn')]:
        g[100,100,9] = gt
        result = corridor_counts(p,g,(0.,0.),.5,evidence=e)
        assert (result['event'],result['priority_event'])==(event,priority)


def test_slow_fill_rejects_opposed_or_direct(monkeypatch):
    label = np.full((200,200,16),4,np.uint8)
    speed = np.zeros((200,200,2),np.float32)
    speed[[49,51],50,0] = 1.7
    x = np.zeros((24,200,200),np.float32)
    def fill():
        return stream_flow.fill_motion(label,*map(np.array,([50],[50],[8])),speed,x)[0,0]
    monkeypatch.setattr(stream_flow,'SLOW_FILL',False)
    assert fill()==0
    monkeypatch.setattr(stream_flow,'SLOW_FILL',True)
    assert np.isclose(fill(),1.7)
    speed[49,50,0] = -1.7
    assert fill()==0
    x[18,50,50] = 1
    speed[49,50,0] = 1.7
    assert fill()==0


def test_overlap_ignores_unknown_and_handles_empty_classes():
    z = torch.zeros(3,17,requires_grad=True)
    loss = overlap_loss(z,z.detach(),torch.tensor([2,0,255]))
    loss.backward()
    assert torch.isfinite(loss) and z.grad[0,2]<0 and z.grad[1,2]>0
    assert not z.grad[2].any()
