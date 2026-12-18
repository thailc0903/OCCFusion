"""Causal polar quality smoothing. Independent from semantic inputs and truth."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .health_v33 import scores, classify, load_selection, _gate
from .health_replay import read_inputs
from .eval_health_v33 import partition
from tools.evaluate_occupancy import confusion_statistics, summarize


class SectorHealth:
    def __init__(self, shape=(200,200), sectors=6):
        x,y = np.indices(shape,dtype=float)+.5
        x -= shape[0]/2
        y -= shape[1]/2
        angles = np.floor((np.arctan2(y,x)+np.pi)*sectors/(2*np.pi)).astype(int)%sectors
        self.ids = angles + sectors*np.digitize(np.hypot(x,y)*.5,[10,25,40])
        self.area = np.maximum(1,np.bincount(self.ids.ravel()))
        self.previous = None
        self.azimuth = np.arctan2(y,x)

    def update(self,q,scene,us):
        a = np.asarray(q,dtype='f')
        if a.shape!=(3,*self.ids.shape) or not np.isfinite(a).all():
            raise ValueError('Expected finite CR, CL, CLR quality planes')
        a = a.clip(0,1)
        pooled = np.stack([np.bincount(self.ids.ravel(),v.ravel())/self.area for v in a])
        if self.previous is not None and scene==self.previous[0]:
            dt = us-self.previous[1]
            if dt<=0:
                raise ValueError('Non-monotone quality timestamp')
            if dt<=750000:
                old = self.previous[2]
                # Suppress smoothing on a sudden outage.
                pooled += np.where(abs(old-pooled)<.15,np.exp(-dt/300000)*(old-pooled),0)
        self.previous = scene,us,pooled
        return np.where(a==0,0,.7*a+.3*pooled[:,self.ids]).astype('f')


def evidence(logits,q,state,scene,us,cameras=None,device='cuda'):
    """Expert divergence in nats. Downweight an isolated vote only on disagreement."""
    import torch
    prior,support = _gate(q)
    filtered = state.update(q,scene,us)
    w = prior[:,None,None]*(.85+.30*filtered)
    if cameras is not None:
        angles = np.deg2rad([0,55,-55,180,110,-110])
        diff = np.abs(np.angle(np.exp(1j*(state.azimuth[None]-angles[:,None,None]))))
        status = np.asarray(cameras,float)
        if status.shape!=(6,) or not np.isfinite(status).all() or np.any((status<0)|(status>1)):
            raise ValueError('Expected six camera reliabilities')
        w[0] *= np.where(diff.min(0)<=np.deg2rad(35),.1+.9*status[diff.argmin(0)],1)
    z = torch.as_tensor(np.stack(logits),device=device).float()
    if not torch.isfinite(z).all():
        raise ValueError('Invalid logits')
    p = z.softmax(-1)
    avg = p.mean(0)
    divergence = (p*(p.clamp_min(1e-12).log()-avg.clamp_min(1e-12).log())).sum(-1)
    jsd = divergence.mean(0)
    weights = torch.as_tensor(w,device=device)[...,None]*torch.exp(-.3*divergence*jsd)
    result = (z*weights[...,None]).sum(0)/weights.sum(0)[...,None]
    result[...,0] -= 1.-.8*support
    result[...,1:11] += 1.25
    return result.cpu().numpy(),jsd.cpu().numpy()


def evaluate(root,out):
    selection,report = load_selection(root)
    model = json.loads(Path(__file__).with_name('health_v33.json').read_bytes())
    if model['base_sha256']!=selection['sha256']:
        raise ValueError('Unexpected base')
    frames = selection['frames']
    split = partition(frames,model['development'])
    ids = [i for i,v in enumerate(split) if v=='holdout']
    if not ids:
        raise ValueError('No independent samples')
    cache = root/'inputs'
    control = json.loads((root/'comparison-v33.json').read_bytes())
    if control['frames']!=frames or control['groups']['holdout']!=ids:
        raise ValueError('Control sample mismatch')
    results = dict(holdout=[frames[i][2] for i in ids],scenarios={},downstream_allowed=False)
    for name in report['scenarios']:
        stats = {'v33':[], 'v4':[]}
        timings = []
        conflict = []
        ablations = [[],[],[]]
        for i in ids:
            scene,_,token,_ = frames[i]
            rows = read_inputs(cache,name,i,token)
            logits = [p['logits'] for p in rows]
            q = [p['quality'] for p in rows]
            # Selection is sparse. No timestamp or continuous history in this cache.
            state = SectorHealth(q[0].shape)
            truth = np.load(cache/f'gt-{i}.npy')
            for j,p in enumerate(rows):
                ablations[j].append(confusion_statistics(p['labels'],truth))
            for key in stats:
                start = perf_counter()
                if key=='v33':
                    fused = scores(logits,q)
                else:
                    fused,jsd = evidence(logits,q,state,scene,0)
                    conflict.append(float(jsd.mean()))
                pred = classify(fused,model['bias'])
                if key=='v4':
                    timings.append((perf_counter()-start)*1000)
                stats[key].append(confusion_statistics(pred,truth))
        row = {k:100*summarize(sum(v))['semantic_miou'] for k,v in stats.items()}
        original = control['scenarios'][name]['holdout']['metrics']
        if abs(row['v33']-100*original['v33']['semantic_miou'])>1e-6:
            raise ValueError('Reference no longer reproducible')
        row.update({k:100*original[k]['semantic_miou'] for k in ('frozen','v31')})
        row['experts'] = {k:100*summarize(sum(v))['semantic_miou'] for k,v in zip(('CR','CL','CLR'),ablations)}
        row.update(delta_pp=row['v4']-row['v33'],jsd=float(np.mean(conflict)),
                   with_copy_p95_ms=float(np.percentile(timings,95)))
        results['scenarios'][name] = row
        print(name,row,flush=True)
    out.mkdir(exist_ok=True,parents=True)
    (out/'health.json').write_text(json.dumps(results,indent=2,allow_nan=False))


if __name__=='__main__':
    evaluate(Path('work/drone-independent23'),Path('work/v4'))
