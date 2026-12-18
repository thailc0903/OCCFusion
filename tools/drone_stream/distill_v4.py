"""Fit only four cross-view gates on simulated views of a precomputed teacher."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .simulation import scene,flight,SOURCE
from .telemetry import CausalTelemetryRingBuffer
from .engine import StreamNet3D,DEFAULT
from .capture import LiftGraph
from tools.urban_lab.stream_features import X,Y


def train(out):
    src = scene()
    net = StreamNet3D(DEFAULT,'cpu',False).net.to('cuda').requires_grad_(False)
    gamma = torch.nn.Parameter(torch.zeros(4,device='cuda'))
    opt = torch.optim.Adam([gamma],lr=.025)
    graph = LiftGraph(np.hypot(X,Y)/70,chromatic=True,gamma=torch.ones_like(gamma))
    with np.load(SOURCE/'occupancy.npz') as d:
        truth = torch.as_tensor(d['labels'].astype('int64'),device='cuda')
        confidence = torch.as_tensor(d['max_softmax_probability'].astype('f'),device='cuda')
    shift = round(src[-1]*2+7)
    ids = torch.arange(12,device='cuda')
    ids = ids[(ids+shift>=0)&(ids+shift<16)]
    target = truth[:,:,ids+shift]
    weight = confidence[:,:,ids+shift]*torch.where(target==0,.1,1.)
    ring = CausalTelemetryRingBuffer()
    losses = []
    for i,lines in enumerate(flight(src,16,0)):
        for line in lines:
            ring.push(line)
        frame = ring.anchor(1000000+i*100000)
        raster = np.zeros((24,200,200),'f')
        radar = frame['radar']
        ij = np.floor(radar[:,:2]*2+100).astype(int)
        keep = ((ij>=0)&(ij<200)).all(1)
        a,b = ij[keep].T
        raster[18,a,b] = 1
        raster[19:21,a,b] = (radar[keep,3:5].T/20).clip(-1,1)
        with torch.inference_mode():
            snapshot = graph.run(frame['lidar'],frame['camera'],raster,len(radar)>0)
        x = snapshot.clone()
        packed = torch.cat([x[:,:4]*gamma[None,:,None,None],x[:,4:]],dim=1)
        logits = net(packed)[0][:,:,ids+4]
        per_cell = torch.nn.functional.cross_entropy(logits.reshape(-1,17),target.flatten(),reduction='none')
        loss = (per_cell*weight.flatten()).sum()/weight.sum().clamp_min(1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            gamma.clamp_(-1,1)
        losses.append(loss.item())
    report = dict(gamma=gamma.tolist(),loss=losses,training_token=src[0],
                  student_sha256=hashlib.sha256(DEFAULT.read_bytes()).hexdigest(),
                  teacher_sha256=hashlib.sha256((SOURCE/'occupancy.npz').read_bytes()).hexdigest(),
                  downstream_allowed=False)
    out.mkdir(parents=True,exist_ok=True)
    (out/'adapter.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report['gamma'])


if __name__=='__main__':
    train(Path('work/v4'))
