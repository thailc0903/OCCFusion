"""Two train-only residual refinement rounds and paired CUDA measurements."""
import hashlib
import os
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .stream_model import StreamNet, frames, check_training, calibrate_head, replay
from .trainval import evaluate

ROOT = Path('work/lab-next13')
PREV = Path('work/lab-next12/eval-rBa7Ce')
PARENT = PREV/'v8.pt'
LABELS = (2,6,7)


def margin_loss(z, base, y):
    # Anchor the competitor to the parent to avoid pushing other VRUs down.
    ids = list(LABELS)
    best, second = base.topk(2).values.float().unbind(-1)
    old = base[...,ids].float()
    other = torch.where(old == best[...,None],second[...,None],best[...,None])
    new = z[...,ids].float()
    gap = old-other
    pred = new-other
    valid = (y!=255)[...,None]
    positive = y[...,None] == y.new_tensor(ids)
    near = valid & (gap > -2) & (gap < 2)
    def mean(value,mask):
        return ((value*mask).flatten(0,-2).sum(0)/mask.flatten(0,-2).sum(0).clamp_min(1)).mean()
    return (1.18*mean(F.softplus(.35-pred),near & positive)
            + mean(F.softplus(.35+pred),near & ~positive)
            + .17*mean((new-old).square(),near))


def train(parent=PARENT,root=ROOT,refine_loss=None,version=None):
    start = perf_counter()
    torch.manual_seed(101)
    rng = np.random.default_rng(101)
    state = torch.load(parent,map_location='cpu',weights_only=True)
    groups = frames()
    check_training(state,groups)
    rows = state['train']
    xs = np.empty((len(rows),24,200,200),np.float16)
    ys = np.empty((len(rows),200,200,16),np.uint8)
    anchors = {k:[] for k in LABELS}
    n = 0
    for folder in (Path('work/lab-next4/features'),Path('work/lab-next5/train/features')):
        assert json.loads((folder/'history.json').read_bytes())==2
        subset = json.loads((folder/'training.json').read_bytes())
        assert subset==rows[n:n+len(subset)]
        for row in subset:
            with np.load(folder/(row['token']+'.npz')) as file:
                xs[n],ys[n] = file['x'],file['y']
            for label in LABELS:
                points = np.argwhere((ys[n]==label).any(2))
                if len(points):
                    anchors[label].append((n,points))
            n += 1
    assert n==len(rows)
    print(torch.cuda.get_device_name(),n,{k:len(v) for k,v in anchors.items()})
    model = StreamNet(state['spatial'],state.get('lidar_gate',False))
    model.load_state_dict(state['state'])
    model.cuda().to(memory_format=torch.channels_last).eval().requires_grad_(False)
    original_bias = model.head[-1].bias.detach().cpu()
    calibrate_head(model,.6,.35)
    if refine_loss:
        # Keep BN statistics and upstream calibration frozen on targeted crops.
        head = model.refiner.requires_grad_(True)
        lr = .00016
    else:
        head = model.add_refiner().train()
        lr = .0015
    opt = torch.optim.AdamW(head.parameters(),lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,12,eta_min=lr/10)
    scaler = torch.cuda.amp.GradScaler()
    losses = []
    for epoch in range(12):
        total = 0.
        for step in range(n//4):
            batch,targets = [],[]
            for k in (*LABELS,None):
                if k:
                    pool = anchors[k]
                    i,points = pool[rng.integers(len(pool))]
                    a,b = np.clip(points[rng.integers(len(points))]-rng.integers(12,76,2),0,112)
                else:
                    i = rng.integers(n)
                    a,b = rng.integers(0,113,2)
                x = xs[i,:,a:a+88,b:b+88].copy()
                y = ys[i,a:a+88,b:b+88]
                for axis in (0,1):
                    if rng.random()<.5:
                        x,y = np.flip(x,axis+1),np.flip(y,axis)
                        x[19+axis] *= -1
                batch.append(x)
                targets.append(y)
            xx = torch.from_numpy(np.stack(batch)).cuda().contiguous(memory_format=torch.channels_last)
            yy = torch.from_numpy(np.stack(targets)).cuda()
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                z,base = model(xx,True)
            loss = (refine_loss or margin_loss)(z,base,yy)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.detach()
        schedule.step()
        losses.append(float(total/(step+1)))
        if not np.isfinite(losses[-1]):
            raise ValueError('Nonfinite loss')
        print(epoch+1,losses[-1],round(perf_counter()-start,1))
        if epoch in (5,11):
            prefix = version or ('v11' if refine_loss else 'v10')
            folder = root/(prefix+('a' if epoch==5 else 'b'))
            folder.mkdir(exist_ok=True,parents=True)
            weights = {k:t.detach().cpu() for k,t in model.state_dict().items()}
            weights['head.2.bias'] = original_bias
            info = {prefix+'_loss':losses,prefix+'_seconds':perf_counter()-start,
                    prefix+'_parent':hashlib.sha256(parent.read_bytes()).hexdigest()}
            torch.save(dict(state,state=weights,**info),folder/'model.pt')


def calibrated(name):
    folder = ROOT/name
    folder.mkdir(exist_ok=True)
    state = torch.load(ROOT/'v10a/model.pt',map_location='cpu',weights_only=True)
    w = state['state']
    # Temper the trained correction and retain its class/height selectivity.
    for key in ('refiner.2.weight','refiner.2.bias'):
        w[key].view(16,3,-1).mul_(torch.tensor([.5,.25,.2])[None,:,None])
    w['compact_bias'] = torch.tensor([[.45,.4,.19],[.02,.02,-.13]])
    if name=='v10d':
        w['compact_bias'] = torch.tensor([[.32,.28,.10],[.08,.05,-.06]])
    if name=='v10e':
        w['compact_bias'] = torch.tensor([[.25,.22,.03],[-.02,-.08,-.20]])
        w['return_bias'] = torch.tensor([.65,.55,.38])
    if name=='v10f':
        # Prefer the compact vertical pattern over isolated direct returns.
        w['compact_bias'] = torch.tensor([[.32,.40,.28],[.08,.02,-.24]])
    torch.save(state,folder/'model.pt')


def benchmark(folder):
    ck = folder/'model.pt'
    replay(ck,folder,paced=True,forecast=True,free_bias=.6,capture=True,robust=True,
           consensus=True,dynamic_bias=.35,mirror=True,history=2,fused=folder.name not in ('v10a','v10b'))
    evaluate(Path('data/trainval-eval'),PARENT,ck,Path('data/downloads/val.zip'),
             folder/'part01.json',True,PREV/'v8/part01.json')


if __name__=='__main__':
    os.environ.setdefault('URBAN_EXTENDED','1')
    os.environ.setdefault('URBAN_THIN_FILTER','1')
    if not (ROOT/'v10b/model.pt').exists():
        train()
    for name in ('v10a','v10b','v10c','v10d','v10e','v10f'):
        if not (ROOT/name/'part01.json').exists():
            if name not in ('v10a','v10b'):
                calibrated(name)
            benchmark(ROOT/name)
