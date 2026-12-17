import json

import pytest
import torch

from tools.urban_lab.stream_model import vulnerable_loss,check_training
from tools.urban_lab.rare_train import check_extra


def test_ignored_voxels_have_no_gradient():
    x = torch.zeros(4,17,requires_grad=True)
    loss = vulnerable_loss(x,torch.tensor([2,6,7,255]))
    loss.backward()
    assert torch.isfinite(loss) and not x.grad[-1].any()
    assert all(x.grad[i,k]<0 for i,k in enumerate([2,6,7]))


def test_background_hard_negative():
    x = torch.zeros(3,17)
    labels = torch.tensor([0,15,255])
    neutral = vulnerable_loss(x,labels)
    x[2,7] = 15
    torch.testing.assert_close(neutral,vulnerable_loss(x,labels))
    x[1,7] = 15
    assert vulnerable_loss(x,labels)>neutral
    assert vulnerable_loss(x,torch.full((3,),255))==0


def test_trainval_identity(tmp_path):
    from nuscenes.utils.splits import train,val
    names = [train[0],train[1],val[0]]
    meta = [dict(token=str(i),name=n) for i,n in enumerate(names)]
    (tmp_path/'scene.json').write_text(json.dumps(meta))
    (tmp_path/'sample.json').write_text(json.dumps([
        dict(token=f't{i}',scene_token=str(i)) for i in range(3)]))
    groups = dict(train=[dict(token='t0',scene=names[0])],validation=[])
    good = dict(token='t1',scene=names[1])
    check_extra([good],groups,tmp_path)
    check_training({'train':groups['train']},groups)
    for rows in [[],[good,good],groups['train'],[dict(token='t2',scene=names[2])],
                 [dict(token='t2',scene=names[1])]]:
        with pytest.raises(ValueError):
            check_extra(rows,groups,tmp_path)
