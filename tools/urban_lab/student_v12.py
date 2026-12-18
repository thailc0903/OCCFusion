"""Precision-oriented fine tuning of the v11e residual, paired CUDA evaluation."""
from pathlib import Path
import sys
import torch
from torch.nn import functional as F
from .student_v10 import train, LABELS
from .stream_model import replay
from .trainval import evaluate

ROOT = Path('work/lab-next15')
BASE = Path('work/lab-next14/v11e')


def precision_loss(z,base,y):
    ids = list(LABELS)
    best = base.topk(2).values.float()
    old = base[...,ids].float()
    other = torch.where(old==best[...,:1],best[...,1:],best[...,:1])
    margin = z[...,ids].float()-other
    positive = y[...,None]==y.new_tensor(ids)
    valid = (y!=255)[...,None]
    near = valid & ((old-other).abs()<2)
    def count(x):
        return x.flatten(0,-2).sum(0)
    def mean(x,mask):
        return (count(x*mask)/count(mask).clamp_min(1)).mean()
    p = (2*margin).sigmoid()
    tp = count(p*positive)
    fp = count(p*(valid & ~positive))
    fn = count((1-p)*positive)
    overlap = 1-(tp+1)/(tp+.65*fp+.35*fn+1)
    return (mean(F.softplus(.25-margin),near & positive)
            +1.12*mean(F.softplus(.25+margin),near & ~positive)
            +.22*mean((margin-(old-other)).square(),near)+1.5*overlap.mean())


def build(name):
    fraction,offsets = {
        'v12c':(.2,{2:-.25,6:-.24,7:-.055,8:.22,12:.25}),
        'v12d':(.08,{2:-.21,6:-.23,7:-.07,8:.35,12:.40,10:.04}),
    }[name]
    state = torch.load(ROOT/'v12b/model.pt',map_location='cpu',weights_only=True)
    parent = torch.load(BASE/'model.pt',map_location='cpu',weights_only=True)
    for k,t in state['state'].items():
        if k.startswith('refiner.') and t.is_floating_point():
            t.copy_(torch.lerp(parent['state'][k],t,fraction))
    for label,bias in offsets.items():
        state['state']['head.2.bias'].view(16,17)[:,label] += bias
    folder = ROOT/name
    folder.mkdir(parents=True,exist_ok=True)
    torch.save(dict(state,v12_fraction=fraction,v12_offsets=offsets),folder/'model.pt')


def benchmark(folder):
    ck = folder/'model.pt'
    replay(ck,folder,paced=True,forecast=True,free_bias=.6,capture=True,robust=True,
           consensus=True,dynamic_bias=.35,mirror=True,history=2,fused=True)
    evaluate(Path('data/trainval-eval'),BASE/'model.pt',ck,Path('data/downloads/val.zip'),
             folder/'part01.json',True,BASE/'part01.json')


if __name__=='__main__':
    if sys.argv[1]=='train':
        train(BASE/'model.pt',ROOT,precision_loss,version='v12')
    else:
        for name in sys.argv[1:]:
            if name not in ('v12a','v12b'):
                build(name)
            benchmark(ROOT/name)
