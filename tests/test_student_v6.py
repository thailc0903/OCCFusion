import numpy as np
import torch
from tools.urban_lab.stream_model import StreamNet, pedestrian_loss, pedestrian_rows
from tools.urban_lab.stream_flow import depth_supported, fill_motion


def test_refit_keeps_other_logits():
    model = StreamNet(spatial=True)
    head = pedestrian_rows(model)
    opt = torch.optim.Adam(head.parameters(),lr=.0005)
    x = torch.randn(2,24,12,12)
    z,base = model(x,return_base=True)
    y = torch.arange(z.numel()//17)%17
    pedestrian_loss(z,base,y).backward()
    opt.step()
    assert (model(x)!=base).reshape(-1,17).any(0).nonzero().flatten().tolist()==[7]


def test_gradient_on_confusion_and_unknown():
    scores = torch.zeros(4,17,requires_grad=True)
    pedestrian_loss(scores,scores.detach(),torch.tensor([7,0,15,255])).backward()
    g = scores.grad[:,7]
    assert g[0]<0 and g[1]>0 and g[2]>0 and g[3]==0


def test_no_demote_low_foliage_or_supported_or_mixed():
    labels = np.zeros((1,1,5,16),np.uint8)
    labels[...,13:15] = 16
    labels[0,0,1,8] = 16
    labels[0,0,2,7] = 7
    labels[0,0,3,12] = 15
    score = np.array([[[4,4,4,4,10]]])
    mask = np.ones_like(score,bool)
    assert depth_supported(labels,score,mask,True,True,True).flatten().tolist()==[False,True,True,True,True]


def test_velocity_fill_requires_same_class_and_consensus():
    labels = np.zeros((200,200,16),np.uint8)
    labels[99:102,100,7] = 4
    speed = np.zeros((200,200,2),np.float32)
    raster = np.zeros((24,200,200),np.float32)
    xyz = np.nonzero(labels)
    def vx():
        return fill_motion(labels,*xyz,speed,raster)[1,0]
    speed[99,100,0] = 5
    assert vx()==0
    speed[101,100,0] = -5
    assert vx()==0
    speed[101,100,0] = 5
    assert vx()==5 and speed[100,100,0]==0
    raster[18,100,100] = 1
    assert vx()==0
    raster[18,100,100] = 0
    labels[101,100,7] = 6
    assert vx()==0
