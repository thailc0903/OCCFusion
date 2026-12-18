"""Compare forecasts on identical frozen v12d labels. No validation target in prediction."""
from .gru_v41 import ROOT,OUT,Features,MicroGRU,flow
from time import perf_counter
import torch
import numpy as np
import cv2
import json
import hashlib


@torch.inference_mode()
def generate():
    from .flow_v4 import Matcher
    from tools.forecasting.flow_gt import AnnotationFlowIndex
    from .stream_features import DATA
    index = AnnotationFlowIndex(DATA)
    tracked = {}
    meta = json.loads((OUT/'training.json').read_bytes())
    run = json.loads((ROOT/'stream.json').read_bytes())
    if (not flow.PERSISTENT_MARGIN or not flow.WEIGHTED_RADAR or meta['sigma']!=flow.RADAR_SIGMA
        or meta['student']!=run['sha256'] or meta['sha256']!=hashlib.sha256((OUT/'gru.pt').read_bytes()).hexdigest()
        or {r['scene'] for r in run['frames']}&set(meta['training']+meta['development'])):
        raise ValueError('Incompatible operating point or scene leakage')
    features = Features()
    model = MicroGRU().cuda()
    model.load_state_dict(torch.load(OUT/'gru.pt',weights_only=True)['state'])
    model.eval()
    labels = np.load(ROOT/'stream-labels.npy',mmap_mode='r')
    scene,last = None,0
    times = []
    variants = {k:{} for k in ('control','gru','guarded')}
    narrow = {}
    for row,a in zip(run['frames'],labels,strict=True):
        token = row['token']
        t = features.tables['_sd_by_sample'][token]['LIDAR_TOP']['timestamp']
        if scene!=row['scene'] or not 0<t-last<=750000:
            hidden = torch.zeros((1,8,50,50),device='cuda')
            matcher = Matcher()
        scene,last = row['scene'],t
        h,x = features.read(token)
        torch.cuda.synchronize()
        start = perf_counter()
        delta,hidden = model.pooled(h,hidden)
        correction = delta[0].permute(1,2,0).cpu().numpy()
        times.append(1000*(perf_counter()-start))
        speed = flow.radar_velocity(x,True,True)
        tangent,_ = matcher.update(a,speed,index.global_from_lidar(token),t/1e6)
        if token not in run['future']['tokens']:
            continue
        tracked[token] = flow.rollout(a,x,speed=tangent)[0]
        from .residual_v4 import apply_residual
        for key,gain in [('control',0),('gru',1),('guarded',.25)]:
            estimate = apply_residual(speed,correction,gain)
            variants[key][token] = flow.rollout(a,x,speed=estimate)
        witness = flow.radar_velocity(x,True,True,kernel=cv2.getGaussianKernel(7,1.55,cv2.CV_32F))
        narrow[token] = flow.rollout(a,x,speed=witness)[0]
    return variants,narrow,times,run,tracked


def main():
    cv2.setNumThreads(1)
    from .review_v41 import masks
    variants,narrow,times,run,tracked = generate()
    def review(token,labels,points):
        return masks(labels,tracked[token],narrow[token],points)
    report = dict(downstream_allowed=False,analysis_only_no_vehicle_control=True,
                  gru_ms=np.percentile(times,[50,95,100]).tolist(),frames=len(times))
    for key,pred in variants.items():
        r = flow.evaluate(pred,True,alternate=narrow,review=review if key=='gru' else None)
        for name,groups in r.get('review',{}).items():
            print(name,groups['shifted']['priority'],groups['original']['priority'],flush=True)
        if key=='control' and r['flow']!=run['future']['flow']:
            raise ValueError('Baseline drift')
        if 'review' in r:
            r['priority_v41'] = r['review']['combined']
        report[key] = r
        print(key,r['flow']['pooled_dynamic_epe_mps'],r['flow']['ADE_m'],r['flow']['FDE_m'],
              r['alerts']['shifted']['priority'],r['alerts']['original']['priority'],flush=True)
        (OUT/'metrics.json').write_text(json.dumps(report,allow_nan=False))


if __name__=='__main__':
    main()
