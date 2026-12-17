from copy import deepcopy
import numpy as np
import pytest
import torch

from tools.urban_lab.stream_model import refinement_loss
from tools.urban_lab.stream_flow import radar_velocity, depth_supported
from tools.urban_lab.student_report import alert_delta


@pytest.mark.parametrize('label',[2,6,7])
def test_margin_recovers_positive_and_suppresses_confusion(label):
    x = torch.zeros(3,17)
    x[0,0] = 2
    x[1,label] = 3
    x.requires_grad_()
    anchor = x.detach().clone().requires_grad_()
    loss = refinement_loss(x,anchor,torch.tensor([label,15,255]))
    loss.backward()
    assert torch.isfinite(loss) and anchor.grad is None
    assert x.grad[0,label]<0 and x.grad[1,label]>0
    assert not x.grad[2].any()


def test_all_unknown():
    x = torch.zeros(5,17,requires_grad=True)
    loss = refinement_loss(x,x,torch.full((5,),255))
    loss.backward()
    assert loss.item()==0 and not x.grad.any()


def test_suppress_only_thin_unsupported_static():
    labels = np.zeros((1,1,8,16),np.uint8)
    labels[0,0,:,7] = [2,6,7,4,15,16,15,7]
    labels[0,0,5,8] = 16
    support = np.full((1,1,8),3,np.uint8)
    support[0,0,6]=10
    retained = np.ones_like(support,dtype=bool)
    retained[0,0,7]=False
    assert depth_supported(labels,support,retained).flatten().tolist()==[True]*4+[False,True,True,False]


def test_distance_weighting():
    x = np.zeros((24,200,200),np.float32)
    x[18:20,100,100] = (1,.5)
    def vx(weighted):
        return radar_velocity(x,True,True,local=False,shrink=False,weighted=weighted)[...,0]
    assert vx(True)[100,100] == 10
    assert vx(True)[103,103]==0 and vx(False)[103,103]>0
    x[18:20,100,103] = (1,-.5)
    assert vx(True)[100,100] > vx(False)[100,100]
    assert vx(True)[100,103] < 0


def test_no_net_change_can_hide_new_miss():
    base = {}
    for name,n in [('original',78),('shifted',312)]:
        base[name] = dict(events=[dict(token=i,horizon=1,offset=0,valid_voxels=3,event='tp',
            priority_event='tp' if i else 'fn') for i in range(n)])
    new = deepcopy(base)
    new['original']['events'][0]['priority_event']='tp'
    new['original']['events'][1]['priority_event']='fn'
    assert alert_delta(base,new)['original_priority_event']['fn']==dict(before=1,after=1,added=1,fixed=1)
    new['original']['events'][1]['priority_event']='fp'
    with pytest.raises(ValueError):
        alert_delta(base,new)
