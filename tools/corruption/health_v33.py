"""Signal-only logit fusion with a fixed, development-only class intercept."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from .health_replay import pool, read_inputs
from .verify_independent import validate_selection


def _gate(quality):
    # Reconstruct the exact v3.1 margins without modifying its frozen source.
    saturation = float(np.clip((np.mean(quality[1])-.90)/.10,0,1))
    support = float(np.clip((np.mean(quality[2])-.56)/.02,0,1))
    prior = np.array([1.25,.75,1.],dtype='f')
    prior += support*np.array([-.65,.25,.25],dtype='f')
    prior = (1-saturation)*prior+saturation*np.array([.15,.10,1],dtype='f')
    return prior,support


def scores(logits, quality):
    prior,support = _gate(quality)
    z = pool(logits,quality,mode='logits',prior=prior)
    z[...,0] -= 1.-.8*support
    z[...,1:11] += 1.25
    return z


def _bias(bias):
    b = np.asarray(bias,dtype='f')
    if b.shape!=(17,) or not np.isfinite(b).all() or np.abs(b).max()>2 or b[0]!=0:
        raise ValueError('Expected 17 bounded offsets with free as reference')
    return b


def classify(z, bias):
    return (z+_bias(bias)).argmax(-1).astype('uint8')


def fuse(logits, quality, bias):
    return classify(scores(logits,quality),bias)


def fuse_cuda(logits, quality, bias, device='cuda'):
    """FP32 accumulation on CUDA for three cached FP16 score volumes."""
    import torch
    if len(logits)!=3 or len(quality)!=3:
        raise ValueError('Expected CR, CL, CLR')
    shape = logits[0].shape
    if (len(shape)!=4 or shape[-1]!=17 or any(x.shape!=shape for x in logits)
            or any(q.shape!=shape[:2] or not np.isfinite(q).all() for q in quality)):
        raise ValueError('Invalid ensemble shape or signal')
    prior,support = _gate(quality)
    weights = prior[:,None,None]*(.85+.30*np.stack(quality).astype('f').clip(0,1))
    weights /= weights.sum(0)
    tensor = torch.as_tensor
    with torch.inference_mode():
        z = torch.zeros(shape,device=device,dtype=torch.float32)
        for x,w in zip(logits,weights):
            z += tensor(x,device=device).float()*tensor(w,device=device)[...,None,None]
        z[...,0] -= 1.-.8*support
        z[...,1:11] += 1.25
        z += tensor(_bias(bias),device=device)
        if not torch.isfinite(z).all().item():
            raise ValueError('Invalid model logits')
        return z.argmax(-1).byte().cpu().numpy()


def load_selection(root):
    sel = json.loads((root/'selection.json').read_text())
    rep = json.loads((root/'robustness_report.json').read_text())
    digest = hashlib.sha256(Path(__file__).with_name('health_replay.py').read_bytes()).hexdigest()
    validate_selection(sel,rep,digest)
    return sel,rep


GRID = np.arange(-2,2.01,.25)


def marginal_counts(z,truth):
    """Per-class one-vs-runner-up TP and FP curves over fixed candidate shifts."""
    valid = truth!=255
    z = z[valid]
    y = truth[valid]
    winner = z.argmax(1)
    idx = np.arange(len(z))
    top = z[idx,winner].copy()
    z[idx,winner] = -np.inf
    second = z.max(1)
    z[idx,winner] = top
    result = np.zeros((17,3,len(GRID)),np.int64)
    for k in range(1,17):
        margin = np.where(winner==k,second,top)-z[:,k]
        # Strictly beating a competing class is sufficient, ties near a
        # threshold are resolved by argmax when scoring complete predictions.
        bin_id = np.searchsorted(GRID,margin,side='right')
        mask = y==k
        result[k,0] = mask.sum()
        for j,chosen in enumerate((mask,~mask),1):
            result[k,j] = np.bincount(bin_id[chosen],minlength=len(GRID)+1).cumsum()[:-1]
    return result


def choose_bias(curves):
    # Equal scenario weighting, regularization toward zero. Suppress unsupported
    # classes and shrink updates from classes seen in only one or two scenes.
    counts = np.asarray(curves)
    support = (counts[:,:, :,0,0]>0).any(axis=0).sum(0)
    gt,tp,fp = counts.sum(1).transpose(2,1,0,3)
    iou = tp/np.maximum(1,gt+fp)
    objective = iou.mean(1)-.002*GRID**2
    delta = GRID[objective.argmax(1)]*np.minimum(1,support/3)*.8
    delta[0] = 0
    return delta.round(5).tolist()


def fit(root,output):
    selection,report = load_selection(root)
    curves = []
    for scenario in report['scenarios']:
        batch = []
        for i,(_,_,token,_) in enumerate(selection['frames']):
            inputs = read_inputs(root/'inputs',scenario,i,token)
            z = scores([x['logits'] for x in inputs],[x['quality'] for x in inputs])
            batch.append(marginal_counts(z,np.load(root/'inputs'/f'gt-{i}.npy')))
        curves.append(batch)
        print('Calibrated',scenario,flush=True)
    model = dict(development=selection['frames'],base_sha256=selection['sha256'],bias=choose_bias(curves))
    with output.open('x') as f:
        json.dump(model,f,indent=2)
    print(model['bias'])


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('development',type=Path)
    p.add_argument('output',type=Path)
    args = p.parse_args()
    fit(args.development,args.output)
