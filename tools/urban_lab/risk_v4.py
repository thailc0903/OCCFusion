"""Scene-weighted conformal risk control of missed occupied voxels."""
import json
from pathlib import Path
import numpy as np


def crc(loss,alpha):
    # One bounded monotone loss curve per independent calibration scene.
    a = np.asarray(loss,float)
    if (a.ndim!=2 or not a.size or not np.isfinite(a).all() or
            a.min()<0 or a.max()>1 or (np.diff(a)>1e-9).any() or not 0<alpha<1):
        raise ValueError('Expected non-increasing bounded scene losses')
    upper = (a.sum(0)+1)/(len(a)+1)
    ok = np.flatnonzero(upper<=alpha)
    return int(ok[0]) if len(ok) else None


def temporal_guard(previous,current,free,visible,margin=4,min_cells=8):
    """Compare registered obstacle footprints. Unknown and border cells cannot witness flicker."""
    import cv2
    a,b = (np.asarray(x,bool) for x in (previous,current))
    if a.shape!=b.shape or a.ndim!=2 or margin<1:
        raise ValueError('Expected aligned footprints')
    kernel = np.ones((2*margin+1,)*2,np.uint8)
    clear = cv2.erode(np.asarray(visible,np.uint8),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
    if not clear.any():
        return 0
    def isolated(x,y,observed_free):
        candidate = x & clear & observed_free
        if not candidate.any():
            return 0
        change = candidate & (cv2.dilate(y.astype('uint8'),kernel)==0)
        if not change.any():
            return 0
        areas = cv2.connectedComponentsWithStats(change.astype('uint8'))[2][1:,4]
        return int(areas[areas>=min_cells].sum())
    return isolated(b,a,free[0])+isolated(a,b,free[1])


def jsd_binary(*probabilities):
    p = np.stack(probabilities).astype(float)
    if len(p)<2 or not np.isfinite(p).all() or p.min()<0 or p.max()>1:
        raise ValueError('Invalid tier probabilities')
    def entropy(x):
        x=x.clip(1e-12,1-1e-12)
        return -x*np.log(x)-(1-x)*np.log1p(-x)
    return entropy(p.mean(0))-entropy(p).mean(0)


def run(out,alpha=.2):
    from scipy.ndimage import distance_transform_cdt
    from .experiment import (SPLITS,DATA,GT,ROOT,sensors,VerifiedAssetLoader,AnnotationFlowIndex,
        SavedDetectionVelocityIndex,load_causal_window_inputs,load_offline_window_targets)
    loader = VerifiedAssetLoader(AnnotationFlowIndex(DATA))
    detector = SavedDetectionVelocityIndex(ROOT/'work_dirs/benchmark_detection_mini_val')
    tables = sensors._load_nuscenes_sensor_tables(DATA)
    def windows(split):
        return [w for w in json.loads((SPLITS/f'{split}_manifest.json').read_bytes())['windows']
                if w['status']=='ready']
    train,test = windows('train'),windows('validation')
    scenes = sorted({w['scene'] for w in train})
    if not scenes or not test or set(scenes)&{w['scene'] for w in test}:
        raise ValueError('Scene leakage or missing examples')
    thresholds = np.r_[np.arange(100,0,-1)/100,np.geomspace(.009,.000001,50),0.]
    def measure(w):
        prior = load_causal_window_inputs(w,loader,detector)
        labels,confidence,_ = loader.load_cached_frame(w['history'][-1])
        now = np.where(labels==0,1-confidence,1-(1-confidence)/16)
        from tools.forecasting.kinematic_priors import materialize_horizon_priors
        z,_ = materialize_horizon_priors(prior.aligned_labels,prior.aligned_prob,prior.aligned_valid,prior.fused_flow_bev)
        probs = np.exp(z[...,0]-np.logaddexp.reduce(z,axis=-1))
        targets,_,_ = load_offline_window_targets(w,loader)
        gt = sensors._load_anchor_gt(tables,w['anchor_token'],GT)
        rows = []
        for p,y in zip([now,*(1-probs)],[gt,*[np.where(t.in_bounds&t.known,t.labels,255) for t in targets]],strict=True):
            pos = (y!=255)&(y>0)
            if not pos.any() or not np.isfinite(p).all():
                raise ValueError('Invalid probabilities or target')
            # Break ties among saturated free predictions via spatial proximity.
            # Preserve the 0.5 operating point and never change the underlying labels.
            distance = distance_transform_cdt(p<.5,metric='taxicab')
            p = np.maximum(p,np.where(distance>0,.49*np.exp(-distance),0.))
            def curve(mask):
                if not mask.any():
                    raise ValueError('No support in calibration frame')
                return np.searchsorted(np.sort(p[mask]),thresholds,side='left')/mask.sum()
            rows.append([curve(pos),1-curve(y==0)])
        return np.array(rows)
    calibration = []
    for scene in scenes:
        group = [w for w in train if w['scene']==scene]
        calibration.append(np.mean([measure(group[i]) for i in sorted({0,len(group)//2,len(group)-1})],axis=0))
        print('calibrated',scene,flush=True)
    table = np.stack(calibration)
    indices = [crc(table[:,i,0],alpha) for i in range(4)]
    scores = np.stack([measure(w) for w in test])
    report = dict(calibration=scenes,validation=sorted({w['scene'] for w in test}),
                  validation_windows=len(test),alpha=alpha,downstream_allowed=False,
                  predictor='cached occupancy + causal kinematic prior',horizons=[])
    for h,k in enumerate(indices):
        row = dict(seconds=h*.5,calibrated=k is not None)
        if k is not None:
            row.update(threshold=thresholds[k],calibration_upper=(table[:,h,0,k].sum()+1)/(len(scenes)+1),
                       miss=scores[:,h,0,k].mean(),false_positive=scores[:,h,1,k].mean(),
                       base_miss=scores[:,h,0,50].mean(),base_fp=scores[:,h,1,50].mean())
        report['horizons'].append(row)
    out.mkdir(exist_ok=True,parents=True)
    (out/'crc.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(report)


if __name__=='__main__':
    run(Path('work/v4'))
