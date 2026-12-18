"""CPU-only evidence, uncertainty and risk. No edits to the model output."""
import cv2
import numpy as np
from tools.urban_lab.algorithms import FlowGate,column_evidence,column_exposure
from tools.urban_lab.tracking import Tracker
from tools.forecasting.flow_gt import DYNAMIC_CLASS_IDS


def masks(labels):
    # The vehicle grid uses bins 4:14, equivalent to drone bins 0:10.
    table = np.zeros(256,'uint8')
    table[[1,*DYNAMIC_CLASS_IDS,8,15,16]] = 1
    table[[2,6,7,8]] |= 2
    table[list(DYNAMIC_CLASS_IDS)] |= 4
    flags = cv2.LUT(labels.reshape(-1,16),table)
    def any_column(values):
        return cv2.reduce(values,1,cv2.REDUCE_MAX).reshape(labels.shape[:-1]).astype(bool)
    band = flags[:,:10]
    occupied = any_column(band&1)
    vertical = any_column(flags[:,3:7]&flags[:,4:8]&1)
    vulnerable = any_column(band&2)
    moving = (flags[:40000]&4).reshape(labels.shape[1:])!=0
    return occupied,vertical,vulnerable,moving


def strata(xyz,altitude):
    return (np.linalg.norm(xyz[...,:2],axis=-1)>=20).astype(int)+2*int(altitude>=25)


def groups():
    g = np.ones(17,int)
    g[0] = 0
    g[list(DYNAMIC_CLASS_IDS)] = 2
    g[[2,6,7]] = 3
    return g


def probabilities(logits,temperature):
    if not np.isfinite(temperature) or temperature<=0 or logits.shape[-1]!=17 or not np.isfinite(logits).all():
        raise ValueError('Invalid logits or temperature')
    z = np.exp((logits-logits.max(-1,keepdims=True))/temperature)
    return z/z.sum(-1,keepdims=True)


def calibrate(logits,truth,regions,alpha=.1,temperature=1.):
    if (not 0<alpha<1 or logits.shape!=(truth.size,17) or not truth.size or truth.ndim!=1
            or truth.dtype.kind not in 'iu' or regions.shape!=truth.shape or regions.dtype.kind not in 'iu'
            or np.any((regions<0)|(regions>3)) or np.any((truth<0)|(truth>=17))):
        raise ValueError('Invalid calibration data')
    p = probabilities(logits,temperature)
    scores = 1-p[np.arange(len(truth)),truth]
    table = np.ones((4,4))
    for r,g in np.ndindex(table.shape):
        sample = scores[(regions==r)&(groups()[truth]==g)]
        k = int(np.ceil((len(sample)+1)*(1-alpha)))
        if k<=len(sample):
            table[r,g] = np.partition(sample,k-1)[k-1]
    return table


def uncertainty(logits,regions,table,temperature=1.):
    # First axis indexes ensemble members. A single model has no measured JSD.
    p = probabilities(logits,temperature)
    avg = p.mean(0)
    def entropy(x):
        return -(x*np.log(x.clip(1e-12))).sum(-1)
    sets = (1-avg)<=table[regions[...,None],groups()]
    flat = sets.reshape(-1,17)
    flat[np.arange(len(flat)),avg.reshape(-1,17).argmax(1)] = True
    return dict(set_size=sets.sum(-1),entropy=entropy(avg),
                jsd=entropy(avg)-entropy(p).mean(0) if len(p)>1 else None)


class Safety:
    def __init__(self,gate=None):
        self.tracker = Tracker()
        self.gate = gate or FlowGate()

    def check(self,labels,prior,learned,boxes,seconds,points,seed,car,gain,ego=(0.,4.),drift=None,uq=None,radar=None,
              sparse=None):
        if labels.shape!=(3,200,200,16) or labels.dtype!=np.uint8:
            raise ValueError('Expected three uint8 forecast grids')
        if sparse is None:
            flow = self.gate.predict(labels,prior,learned)
            excessive = int((np.einsum('...d,...d->...',flow,flow)>55**2).sum())
        else:
            # rollout has one velocity source. Identical gate inputs reduce to
            # the prior. Match dense_flow's last-write semantics at collisions.
            if len(sparse)!=3 or prior is not None or learned is not None:
                raise ValueError('Sparse audit expects three single-source fields')
            flow = None
            excessive = 0
            for h,(idx,vel) in enumerate(sparse):
                unique,last = np.unique(idx[::-1],return_index=True)
                vectors = vel[::-1][last]
                dynamic = np.isin(labels[h].ravel()[unique],DYNAMIC_CLASS_IDS)
                excessive += int(((np.einsum('ij,ij->i',vectors,vectors)>55**2)&dynamic).sum())
                if h==0 and boxes:
                    first = np.zeros((*labels.shape[1:],2),'f')
                    first.reshape(-1,2)[unique] = vectors
                    prior = first[None]
        tracks = self.tracker.update(seconds,boxes)
        obstacle,vertical,vulnerable,moving = masks(labels)
        p = points.copy()
        p[:,2] -= 1.5
        support = column_evidence(obstacle,vertical,vulnerable,p)
        confirmed = obstacle & ((support>=2)|(vulnerable & (support>0)))
        shadow = (car==0).all(-1)
        uncertain = shadow if uq is None else uq>1
        risk,footprint = column_exposure(obstacle,ego,shadow,uncertain,confirmed=confirmed)
        total = int((shadow&footprint).sum())
        recovered = int((shadow&footprint&gain.any(-1)).sum())
        mismatch = 0
        for b in boxes:
            x,y = np.floor(np.array(b['translation'][:2])*2+100).astype(int)
            if 0<=x<200 and 0<=y<200:
                mask = moving[x,y]
                conflict = not mask.any() or np.linalg.norm(prior[0,x,y,mask,:2].mean(0)-b['velocity'])>5
                if radar is not None and len(radar):
                    near = np.linalg.norm(radar[:,:2]-b['translation'][:2],axis=1)<2
                    if near.any():
                        conflict |= np.linalg.norm(np.median(radar[near,3:5],axis=0)-b['velocity'])>5
                mismatch += int(conflict)
        floating = moving.any(-1)&(moving.argmax(-1)>6)
        flags = dict(ray=int(((labels[0]!=0)&(seed<0)).sum()),
                     gravity=int(((labels[0]>0)&(np.arange(16)<2)).sum()+floating.sum()),
                     box_occ_radar=mismatch if boxes else None,
                     kinematics=excessive,
                     drift=int(abs(drift)>2) if drift is not None else None,unsupported=int((obstacle&~confirmed).sum()))
        return dict(flags=flags,tracks=tracks,risk=risk,confirmed=int(confirmed.sum()),
                    raw=int(obstacle.sum()),confirmed_subset=not bool((confirmed&~obstacle).any()),
                    blind_cells=total,recovered_cells=recovered,
                    blind_exposure_reduction_pct=100*recovered/total if total else None,
                    calibrated=uq is not None,box_check_available=bool(boxes),
                    gate_weights=self.gate.weights().tolist()),confirmed,flow
