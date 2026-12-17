import torch
import pytest
import numpy as np
from tools.urban_lab.stream_flow import fill_motion


def test_diagonal_velocity_requires_agreement():
    grid = np.zeros((200,200,16),np.uint8)
    grid[[99,100,101],[99,100,101],7] = 4
    speed = np.zeros((200,200,2),np.float32)
    raster = np.zeros((24,200,200),np.float32)
    speed[[99,101],[99,101],0] = 6
    args = (grid,*np.nonzero(grid),speed,raster)
    assert fill_motion(*args)[1,0]==0
    assert fill_motion(*args,diagonal=True)[1,0]==6
    speed[99,99,0] = -6
    assert fill_motion(*args,diagonal=True)[1,0]==0

from tools.urban_lab.stream_model import StreamNet
from tools.urban_lab.student_trials import compose
from tools.urban_lab.transfer_report import read_load


def test_partial_cpu_log(tmp_path):
    path = tmp_path/'load.log'
    path.write_bytes(b'1 1 100\n2 2 200\n3 3 ')
    load,truncated = read_load(path)
    assert truncated and len(load)==2
    path.write_bytes(b'1 1 100\n2 2\n3 3 300\n')
    with pytest.raises(ValueError):
        read_load(path)


def test_compose_checks_backbone_and_preserves_scores(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path)
    a,b = StreamNet().eval(),StreamNet(spatial=True).eval()
    b.load_state_dict(a.state_dict(),strict=False)
    with torch.no_grad():
        a.head[2].bias[7::17].add_(.4)
        b.correction[2].bias.fill_(.25)
    for version,model in [(4,a),(5,b)]:
        folder = tmp_path/f'work/lab-next{version+5}'
        folder.mkdir(parents=True)
        torch.save(dict(train=['a'],init_sha256='x',state=model.state_dict()),folder/f'student-v{version}.pt')
    compose(tmp_path)
    data = torch.randn(1,24,12,12)
    for version in (7,8):
        ck = torch.load(tmp_path/f'v{version}.pt',map_location='cpu',weights_only=True)
        model = StreamNet(spatial=True,lidar_gate=ck['lidar_gate']).eval()
        model.load_state_dict(ck['state'])
        out = model(data)
        torch.testing.assert_close(out[...,[2,6]],b(data)[...,[2,6]])
        if version==7:
            torch.testing.assert_close(out[...,7],a(data)[...,7])
    torch.save(dict(train=['a'],init_sha256='x',state=StreamNet(spatial=True).state_dict()),
               tmp_path/'work/lab-next10/student-v5.pt')
    with pytest.raises(ValueError,match='backbone'):
        compose(tmp_path)


def test_gate_height_and_density_only_affect_pedestrians():
    model = StreamNet(spatial=True).eval()
    data = torch.zeros(3,24,12,12)
    data[1,9:11,6,6] = 1
    data[2,9:11] = 1
    with torch.inference_mode():
        before = model(data)
        model.lidar_gate = True
        delta = model(data)-before
    assert delta.abs().reshape(-1,17).amax(0).nonzero().flatten().tolist()==[7]
    torch.testing.assert_close(delta[:,6,6,9,7],torch.tensor([-.08,.2,-.08]))
