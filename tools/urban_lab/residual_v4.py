"""Optional frozen-stream velocity residual. State belongs to a single producer."""
import torch
from torch import nn
import numpy as np


def apply_residual(speed,correction,gain):
    """Only correct a measured velocity. Preserve empty cells for the causal gap fill."""
    if correction.shape!=speed.shape or not 0<=gain<=1 or not np.isfinite(correction).all():
        raise ValueError('Invalid recurrent residual')
    return relative_velocity(speed,correction,gain)


def relative_velocity(speed,correction,gain=1.):
    # Dimensionless parallel and perpendicular residuals remain bounded by
    # 20% and 10% of the measured velocity, including at train time.
    cross = speed[..., [1,0]].clone() if torch.is_tensor(speed) else speed[..., [1,0]].copy()
    cross[...,0] *= -1
    return speed+gain*(.1*speed*correction[...,:1]+.05*cross*correction[...,1:])


class MicroGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.AvgPool2d(4),nn.Conv2d(48,8,1))
        self.gates = nn.Conv2d(16,16,3,padding=1)
        self.proposal = nn.Conv2d(16,8,3,padding=1)
        self.out = nn.Conv2d(8,2,1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self,features,hidden):
        return self.pooled(self.input[0](features),hidden)

    def pooled(self,features,hidden):
        x = self.input[1](features)
        r,u = self.gates(torch.cat([x,hidden],1)).sigmoid().chunk(2,1)
        proposal = self.proposal(torch.cat([x,r*hidden],1)).tanh()
        state = u*hidden+(1-u)*proposal
        residual = 2*self.out(state).tanh()
        return nn.functional.interpolate(residual,scale_factor=4,mode='bilinear',align_corners=False),state
