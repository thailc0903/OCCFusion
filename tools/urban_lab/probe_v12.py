"""Audit geometrical support variants on frozen replay. No parameter changes."""
from . import stream_flow as flow, audit
from .stream_features import DATA,sensors,rasterize
from .student_report import alert_delta, read
from pathlib import Path
import numpy as np
import cv2,json


def main():
    cv2.setNumThreads(1)
    root = Path('work/lab-next15')
    folder = Path('work/lab-next14/v11e')
    run = read(folder/'stream.json')
    base = run['future']
    tables = sensors._load_nuscenes_sensor_tables(DATA)
    frozen = {}
    for row,a in zip(run['frames'],np.load(folder/'stream-labels.npy')):
        token = row['token']
        if token in base['tokens']:
            x = rasterize(tables,token)[0]
            frozen[token] = flow.rollout(a,x,True,True)
    raw = audit.corridor_counts
    variants,events = {},{}
    def evidence(labels,retained,points):
        band = labels[...,4:14]
        original = flow.vehicle_margin(labels,retained)[...,8:12]
        cells = np.floor(points*2+[100,100,10]).astype(int)
        cells = cells[((cells[:,:2]>=0)&(cells[:,:2]<200)).all(1)&(cells[:,2]>=8)&(cells[:,2]<=11)]
        hits = np.zeros((200,200,4),bool)
        hits[cells[:,0],cells[:,1],cells[:,2]-8] = True
        def density(s,w):
            return np.stack([cv2.boxFilter(a.astype('uint8'),-1,(w,w),normalize=False,
                                             borderType=cv2.BORDER_CONSTANT) for a in s])
        for group,ids in [('vehicle',[3,4,5,9,10]),('static',[1,15,16])]:
            height = np.isin(band,ids).sum(-1)
            for n in (2,3,4):
                cols = (height>=n)&retained
                small = density(cols,3)
                wide = density(cols,5)
                for k in (6,8,10):
                    mask = (small>=3)&(wide>=k)
                    variants[f'{group}_{n}_{k}'] = original|mask[...,None]
                for k in (1,2):
                    hit = density(cols & (hits.sum(-1)>=k),3)
                    variants[f'{group}_{n}_hit{k}'] = original|((small>=2)&(hit>=1))[...,None]
                    if k==1 and group=='vehicle':
                        for w in (4,6,8,10,12):
                            variants[f'backed{n}_{w}'] = original|((small>=2)&(hit>=1)&(wide>=w))[...,None]
                        age = np.arange(3)[:,None,None]
                        variants[f'near{n}'] = original|((small>=2)&(hit>=1)&(age==0))[...,None]
                        variants[f'pair{n}'] = original|((small>=2)&(hit>=2))[...,None]
                        variants[f'edge{n}'] = original|((small>=3)&(hit>=1))[...,None]
                        backed = (small>=2)&(hit>=1)
                        past = np.zeros_like(backed)
                        past[1:] = backed[:-1]
                        variants[f'persist{n}'] = original|(backed&past)[...,None]
                        for j in (0,1,2):
                            elev = density(cols & hits[...,j:].any(-1),3)
                            variants[f'high{n}_{j}'] = original|((small>=2)&(elev>=1))[...,None]
                            variants[f'low{n}_{j}'] = original|((small>=2)&(hit>0)&(elev==0))[...,None]
                        cross = np.stack([cv2.filter2D(s.astype('uint8'),-1,np.array([[0,1,0],[1,0,1],[0,1,0]],np.uint8),borderType=cv2.BORDER_CONSTANT) for s in cols])
                        variants[f'cross{n}'] = original|(backed&(cross>=1))[...,None]
                        variants[f'corner{n}'] = original|(backed&(cross>=2))[...,None]
        return None
    def counts(p,g,ego,seconds,confirmed,offset,**kwargs):
        h = int(seconds*2)-1
        plain = raw(p,g,ego,seconds,confirmed,offset)
        for key,v in variants.items():
            result = plain
            if plain['priority_event'] in ('fn','tn'):
                m = np.zeros_like(p,bool)
                m[...,8:12] = v if v.ndim==3 else v[h]
                result = raw(p,g,ego,seconds,confirmed,offset,evidence=m)
            events.setdefault(key,[]).append(result)
        return plain
    flow.VEHICLE_MARGIN = False
    flow.GEOMETRY = True
    flow.geometric_support = evidence
    audit.corridor_counts = counts
    result = flow.evaluate(frozen,True)
    out = {}
    for key,rows in events.items():
        new = {k:dict(events=[]) for k in ('original','shifted')}
        index = dict(original=0,shifted=0)
        for i,row in enumerate(rows):
            k = 'shifted' if i%5 else 'original'
            new[k]['events'].append(dict(result['alerts'][k]['events'][index[k]],**row))
            index[k]+=1
        d = alert_delta(base['alerts'],new)
        out[key] = d
        print(key,*[d[k+'_priority_event'][v]['added' if v=='fp' else 'fixed'] for k,v in
                    [('original','fp'),('shifted','fp'),('shifted','fn')]])
    (root/'probe.json').write_text(json.dumps(out,indent=2))
    audit.corridor_counts = raw
    flow.VEHICLE_MARGIN = True
    flow.GEOMETRY = False
    for sigma in (2.1,2.4):
        flow.DISTANCE_KERNEL = cv2.getGaussianKernel(7,sigma,cv2.CV_32F)
        changed = {}
        for row,a in zip(run['frames'],np.load(folder/'stream-labels.npy')):
            token = row['token']
            if token in base['tokens']:
                changed[token] = flow.rollout(a,rasterize(tables,token)[0],True,True)
        metrics = flow.evaluate(changed,False)['flow']
        print(sigma,*[metrics[k] for k in ('pooled_dynamic_epe_mps','ADE_m','FDE_m')])


if __name__=='__main__':
    main()
