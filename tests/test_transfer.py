from copy import deepcopy

import numpy as np
import pytest
import torch

from tools.urban_lab.stream_flow import radar_velocity
from tools.urban_lab.stream_model import transfer_loss
from tools.urban_lab.transfer_report import no_extra_alerts


def test_ignore_unknown_and_freeze_both_teachers():
    logits = torch.zeros((5,17),requires_grad=True)
    teachers = [torch.zeros_like(logits,requires_grad=True) for _ in range(2)]
    loss = transfer_loss(logits,*teachers,torch.tensor([0,2,6,7,255]))
    loss.backward()
    assert torch.isfinite(loss) and not logits.grad[-1].any()
    assert all(x.grad is None for x in teachers)
    assert all(logits.grad[i,k]<0 for i,k in enumerate([2,6,7],1))


@pytest.mark.parametrize('label',[0,2,6,7,15,255])
def test_mentor_only_guides_true_vru_voxels(label):
    rare = torch.zeros(1,17)
    vru = rare.clone()
    vru[0,label if label in (2,6,7) else 7] = 9
    y = torch.tensor([label])
    neutral = transfer_loss(rare,rare,rare,y)
    guided = transfer_loss(rare,rare,vru,y)
    if label in (2,6,7):
        assert guided>neutral
    else:
        torch.testing.assert_close(guided,neutral)


def test_near_consensus_preserves_coherent_and_isolated_motion():
    x = np.zeros((24,200,200),np.float32)
    def vector(local):
        return radar_velocity(x,True,True,shrink=False,local=local)[100,100,0]
    for y in (100,101):
        x[18,100,y] = 1
        x[19,100,y] = .5
        assert vector(True)==vector(False)
    x[18,100,103] = 1
    x[19,100,103] = -.5
    assert vector(False)<vector(True)<10
    x[19,100,101] = -.5
    assert vector(True)==vector(False)


@pytest.mark.parametrize('group',['original','shifted'])
@pytest.mark.parametrize('metric',['fp','fn'])
def test_alert_gate_rejects_regression(group,metric):
    base = {k:dict(raw=dict(fp=2,fn=1),priority=dict(fp=1,fn=1),
                   events=[dict(token=i,horizon=1,offset=0,valid_voxels=2) for i in range(n)])
            for k,n in [('original',78),('shifted',312)]}
    trial = deepcopy(base)
    assert no_extra_alerts(base,trial)
    trial[group]['priority'][metric]+=1
    assert not no_extra_alerts(base,trial)
    trial[group]['events'][0]['token']=-1
    with pytest.raises(ValueError):
        no_extra_alerts(base,trial)
