"""Audit geometrical support variants on frozen replay. No parameter changes."""
from . import stream_flow as flow, audit
from .stream_features import DATA,sensors,rasterize
from .student_report import alert_delta, read
from pathlib import Path
import numpy as np
import cv2,json


def main():
    cv2.setNumThreads(1)
    root = Path('work/lab-next14')
    folder = root/'v11a'
    run = read(folder/'stream.json')
    base = read(Path('work/lab-next13/v10f/stream.json'))['future']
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
        obs = np.isin(band,[1,*flow.DYNAMIC_CLASS_IDS,8,15,16])
        cells = np.floor(points*2+[100,100,10]).astype(int)
        cells = cells[((cells[:,:2]>=0)&(cells[:,:2]<200)).all(1)&(cells[:,2]>=8)&(cells[:,2]<=11)]
        hits = np.zeros((200,200,4),bool)
        hits[cells[:,0],cells[:,1],cells[:,2]-8] = True
        for n in [2,3]:
            vert = hits.sum(-1)>=n
            support = cv2.boxFilter(vert.astype('uint8'),-1,(3,3),normalize=False,borderType=cv2.BORDER_CONSTANT)
            for k in [1,2,3,4]:
                variants[f'lidar{n}_{k}'] = (vert & (support>=k))[...,None] & hits
        for key,classes in [('all',[1,*flow.DYNAMIC_CLASS_IDS,8,15,16]),('moving',flow.DYNAMIC_CLASS_IDS),
                            ('vru',[2,6,7]),('vehicle',[3,4,5,9,10]),('static',[1,15,16])]:
            valid = np.isin(band,classes).sum(-1)>=2
            count = np.stack([cv2.boxFilter(s.astype('uint8'),-1,(3,3),normalize=False,borderType=cv2.BORDER_CONSTANT)
                              for s in (retained & valid)])
            for k in (1,2,3,4):
                variants[key+str(k)] = (count>=k)[...,None]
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


if __name__=='__main__':
    main()
