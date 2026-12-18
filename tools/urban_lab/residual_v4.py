"""Optional frozen-stream velocity residual. State belongs to a single producer."""
import torch
from torch import nn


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
        x = self.input(features)
        r,u = self.gates(torch.cat([x,hidden],1)).sigmoid().chunk(2,1)
        proposal = self.proposal(torch.cat([x,r*hidden],1)).tanh()
        state = u*hidden+(1-u)*proposal
        residual = 2*self.out(state).tanh()
        return nn.functional.interpolate(residual,scale_factor=4,mode='bilinear',align_corners=False),state
