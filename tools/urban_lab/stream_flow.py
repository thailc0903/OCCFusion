"""Low-latency constant velocity rollout from the live semantic grid and radar.

This module has no ground truth or future sensor input. The velocity field is
sparse so a caller need not allocate 3 x 640k XYZ vectors for every frame.
"""
import cv2
import numpy as np
import os

from tools.forecasting.flow_gt import DYNAMIC_CLASS_IDS

DYNAMIC = np.isin(np.arange(17),DYNAMIC_CLASS_IDS)
RADAR_SHRINK = os.environ.get('URBAN_RADAR_SHRINK','0') == '1'
LOCAL_RADAR = os.environ.get('URBAN_LOCAL_RADAR','0') == '1'
WEIGHTED_RADAR = os.environ.get('URBAN_WEIGHTED_RADAR','0') == '1'
ADAPTIVE_RADAR = os.environ.get('URBAN_ADAPTIVE_RADAR','0') == '1'
MOTION_GUARD = os.environ.get('URBAN_MOTION_GUARD','0') == '1'
EDGE_GUARD = os.environ.get('URBAN_EDGE_GUARD','0') == '1'
PROPAGATE = os.environ.get('URBAN_PROPAGATE','0') == '1'
DIAGONAL = os.environ.get('URBAN_DIAGONAL','0') == '1'
EXTENDED = os.environ.get('URBAN_EXTENDED','0') == '1'
THIN_FILTER = os.environ.get('URBAN_THIN_FILTER','0') == '1'
SLOW_FILL = os.environ.get('URBAN_SLOW_FILL','0') == '1'
GEOMETRY = os.environ.get('URBAN_GEOMETRY','0') == '1'
VEHICLE_MARGIN = os.environ.get('URBAN_VEHICLE_MARGIN','0') == '1'
FOLIAGE_FILTER = os.environ.get('URBAN_FOLIAGE_FILTER','0') == '1'
DEPTH_SUPPORT = os.environ.get('URBAN_DEPTH_SUPPORT','0') == '1'
GUARD_NEIGHBORS = os.environ.get('URBAN_GUARD_NEIGHBORS','0') == '1'
RADAR_SIGMA = float(os.environ.get('URBAN_RADAR_SIGMA','1.55'))
if not .5<=RADAR_SIGMA<=4:
    raise ValueError('Unsupported radar kernel scale')
DISTANCE_KERNEL = cv2.getGaussianKernel(7,RADAR_SIGMA,cv2.CV_32F)
PERSISTENT_MARGIN = os.environ.get('URBAN_PERSISTENT_MARGIN','0')=='1'


def radar_velocity(raster, robust=False, consensus=False, *, shrink=RADAR_SHRINK, local=LOCAL_RADAR,kernel=None,
                   weighted=WEIGHTED_RADAR, adaptive=ADAPTIVE_RADAR, motion_guard=MOTION_GUARD):
    """Local mean, optionally attenuated by return consistency and sample count."""
    radar = np.moveaxis(raster[18:21],0,-1)
    if motion_guard and not adaptive:
        raise ValueError('Motion guard needs adaptive radar')
    if adaptive and not (weighted and consensus):
        raise ValueError('Adaptive radar needs weighted consensus')
    if robust or consensus:
        radar = np.concatenate((radar, (radar[...,1:]**2).sum(-1,keepdims=True)),axis=-1)
    sums = cv2.boxFilter(radar,-1,(7,7),normalize=False,borderType=cv2.BORDER_CONSTANT)
    count = np.maximum(1,sums[...,:1])
    speed = 20*sums[...,1:3] / count
    if consensus:
        # Retain fast coherent movers. Fill gaps only with multiple agreeing returns.
        wide = cv2.boxFilter(radar,-1,(11,11),normalize=False,borderType=cv2.BORDER_CONSTANT)
        weight = np.maximum(1,wide[...,:1])
        mean = 20*wide[...,1:3]/weight
        energy = 400*wide[...,3:4]/weight
        coherent = (mean**2).sum(-1,keepdims=True) >= .8*np.maximum(energy,1.e-4)
        fill = (sums[...,:1]<1) & (weight>=2) & coherent
        speed = np.where(fill,mean,speed)
        speed *= np.where((sums[...,:1]==1) & ~coherent,.6,1.)
        if weighted:
            if local or shrink:
                raise ValueError('Select one radar variant')
            # Unlike the 3x3 rule this also addresses sparse, single-return cells.
            weights = DISTANCE_KERNEL if kernel is None else kernel
            near = cv2.sepFilter2D(radar,-1,weights,weights,borderType=cv2.BORDER_CONSTANT)
            estimate = 20*near[...,1:3]/np.maximum(near[...,:1],1.e-7)
            multiple = sums[...,:1]>=2
            if adaptive:
                # Keep the lower-variance consensus for multiple coherent movers.
                # Retain spatial weighting at boundaries and for near-stationary returns.
                moving = (speed**2).sum(-1,keepdims=True)>=4.
                multiple &= ~(coherent & moving)
            speed = np.where(multiple,.75*estimate+.25*speed,speed)
            # Do not spread a single unconfirmed distant return across a 7x7 patch.
            far = (sums[...,:1]==1) & (near[...,:1]<.012) & (weight<2)
            if motion_guard:
                # An isolated fast return may be all the evidence for a small mover.
                far &= (speed**2).sum(-1,keepdims=True)<4.
            speed[far[...,0]] = 0
        if local:
            # At object boundaries prefer nearby mutually consistent returns.
            # Keep the original estimate where there is insufficient evidence.
            near = cv2.boxFilter(radar,-1,(3,3),normalize=False,borderType=cv2.BORDER_CONSTANT)
            n = np.maximum(near[...,:1],1.)
            short = 20*near[...,1:3]/n
            energy3 = 400*near[...,3:4]/n
            stable = (short**2).sum(-1,keepdims=True) >= .85*energy3
            disagree = ((speed-short)**2).sum(-1,keepdims=True) > 1.
            use = (n>=2) & stable & disagree
            speed = np.where(use,.8*short+.2*speed,speed)
        if shrink:
            # Shrink weak, conflicting Doppler returns only. Preserve the velocity
            # of coherent groups and of isolated returns without another witness.
            coherence = np.clip((mean**2).sum(-1,keepdims=True)/np.maximum(energy,1.e-4),0.,1.)
            conflict = (weight>=2) & (count<=2) & ~coherent
            speed *= np.where(conflict, .5+.5*coherence, 1.)
    elif robust:
        energy = 400*sums[...,3:4] / count
        coherence = np.minimum(1,(speed**2).sum(-1,keepdims=True)/np.maximum(energy,1e-5))
        speed *= coherence * np.where(count<2,.5,1.)
    speed[(speed**2).sum(-1)<(.8 if robust else .5)**2] = 0
    return speed


def bridge_heights(labels):
    """Fill a single missing height bin between two returns of the same moving class."""
    below, above = labels[...,:-2], labels[...,2:]
    gap = (labels[...,1:-1]==0) & (below==above) & DYNAMIC[below]
    result = labels.copy()
    result[...,1:-1][gap] = below[gap]
    return result


def fill_motion(labels,x,y,z,speed,raster,diagonal=False,extended=EXTENDED):
    """Fill radar gaps only from coherent moving neighbors at the same class and height."""
    motion = speed[x,y]
    gap = np.flatnonzero((motion==0).all(1) & (raster[18,x,y]==0))
    if not len(gap):
        return motion
    # Keep each voxel's own velocity intact. Do not cascade new estimates.
    u,v,w = x[gap],y[gap],z[gap]
    center = labels[u,v,w]
    count = np.zeros(len(gap),np.int32)
    total = np.zeros((len(gap),2),np.float32)
    energy = np.zeros(len(gap),np.float32)
    offsets = ((-1,0),(1,0),(0,-1),(0,1))
    if diagonal:
        offsets += ((-1,-1),(-1,1),(1,-1),(1,1))
    if extended:
        offsets += ((-2,0),(2,0),(0,-2),(0,2))
    for dx,dy in offsets:
        distant = abs(dx)==2 or abs(dy)==2
        if (dx,dy)==(-2,0):
            # Preserve all nearby decisions, including conflicting evidence.
            local_count = count.copy()
            local_total = total.copy()
            local_energy = energy.copy()
        a,b = u+dx,v+dy
        valid = np.flatnonzero((a>=0)&(a<200)&(b>=0)&(b<200))
        if distant:
            valid = valid[labels[u[valid]+dx//2,v[valid]+dy//2,w[valid]]==center[valid]]
        same = valid[labels[a[valid],b[valid],w[valid]]==center[valid]]
        vectors = speed[a[same],b[same]]
        power = np.square(vectors).sum(1)
        threshold = 2.25 if SLOW_FILL else 4.
        count[same] += power>=threshold
        vectors[power<threshold] = 0
        power[power<threshold] = 0
        total[same] += vectors
        energy[same] += power
    # Mean over the moving neighbors only. Reject inconsistent directions.
    if extended:
        preserve = local_count>=2
        count[preserve],total[preserve],energy[preserve] = local_count[preserve],local_total[preserve],local_energy[preserve]
    accept = (count>=2) & (np.square(total).sum(1)>=.95*count*energy)
    motion[gap[accept]] = total[accept]/count[accept,None]
    return motion


def rollout(labels, raster, robust=False, consensus=False, *, last_only=False, speed=None, propagate=PROPAGATE,diagonal=DIAGONAL):
    """Preserve stationary surfaces. Move supported dynamic voxels in anchor coordinates."""
    if labels.shape != (200,200,16) or labels.dtype != np.uint8 or labels.max()>=17:
        raise ValueError('Invalid semantic grid')
    if raster.shape != (24,200,200) or not np.isfinite(raster[18:21]).all():
        raise ValueError('Invalid radar features')
    # 3.5 m wide local association. Radar velocities are ego-motion compensated.
    if speed is None:
        speed = radar_velocity(raster,robust,consensus)
    elif speed.shape!=(200,200,2) or not np.isfinite(speed).all():
        raise ValueError('Invalid radar velocity')
    dynamic = cv2.LUT(labels.reshape(-1,16), np.pad(DYNAMIC.astype(np.uint8),(0,239)))
    x,y,z = np.unravel_index(np.flatnonzero(dynamic),labels.shape)
    motion = fill_motion(labels,x,y,z,speed,raster,diagonal) if propagate else speed[x,y]
    steps = (3,) if last_only else (1,2,3)
    output = np.repeat(labels[None],len(steps),axis=0)
    output[:,x,y,z] = 0
    flows = []
    for h, step in enumerate(steps):
        # 0.5 m per cell, dt = (h+1)*0.5 s.
        dx,dy = np.rint(motion*step).astype('i').T
        xx,yy = x+dx,y+dy
        inside = (xx>=0)&(xx<200)&(yy>=0)&(yy<200)
        ids = np.flatnonzero(inside)
        ids = ids[output[h,xx[ids],yy[ids],z[ids]]==0]
        target = (xx[ids],yy[ids],z[ids])
        output[h][target]=labels[x[ids],y[ids],z[ids]]
        flows.append((np.ravel_multi_index(target,labels.shape).astype('i'),motion[ids]))
    return output,flows


def dense_flow(flows):
    result = np.zeros((len(flows),200*200*16,3),dtype='f')
    for h,(indices,vectors) in enumerate(flows):
        result[h,indices,:2] = vectors
    return result.reshape(len(flows),200,200,16,3)


def depth_supported(labels,support,retained,guard=GUARD_NEIGHBORS,edge=EDGE_GUARD,foliage=FOLIAGE_FILTER):
    """Demote thin unsupported static columns only. Keep VRUs and direct LiDAR evidence."""
    band = labels[...,4:14]
    protected = np.isin(band,[1,*DYNAMIC_CLASS_IDS,2,6,7,8]).any(-1)
    static = ((band==15)|(band==16)).sum(-1)
    keep = protected | (support==10) | (static>=2)
    if guard:
        # Preserve thin edges of supported obstacles within one BEV cell.
        # Dilate each horizon separately, without adding any new detections.
        # A thick but unsupported static prediction is not independent evidence
        # for its thin neighbors. Strong evidence and VRUs still protect edges.
        seeds = (protected | (support==10)) if edge else keep
        nearby = np.stack([cv2.dilate(frame.astype('uint8'),None) for frame in seeds])
        keep |= (nearby>0) | (support>=(6 if edge else 4))
    if foliage:
        # Only demote overhanging foliage at the top of the review band,
        # with a gap beneath and a continuation above. Preserve direct hits.
        canopy = ((band[...,-1]==16) & (labels[...,14]==16) &
                  (band[...,-2]==0) & (static==1) & ~protected & (support<10))
        keep &= ~canopy
    if THIN_FILTER:
        # A weak single car/barrier voxel stays visible for manual review.
        obstacles = np.isin(band,[1,*DYNAMIC_CLASS_IDS,8,15,16])
        weak = (obstacles.sum(-1)==1) & ((band==1)|(band==4)).any(-1)
        keep &= ~(weak & (support<=4))
    return retained & keep


def vehicle_margin(labels,retained):
    """Half-meter margin only at dense supported motor-vehicle boundaries."""
    band = labels[...,4:14]
    strong = retained & (np.isin(band,[3,4,5,9,10]).sum(-1)>=2)
    neighbors = np.stack([cv2.boxFilter(s.astype('uint8'),-1,(3,3),normalize=False,
                                        borderType=cv2.BORDER_CONSTANT) for s in strong])
    extra = np.zeros_like(labels,dtype=bool)
    extra[...,8:12] = neighbors[...,None]>=4
    return extra


def persistent_margin(labels,retained,points):
    """Additional review margin backed by LiDAR and consecutive forecast steps."""
    extra = vehicle_margin(labels,retained)
    columns = retained & (np.isin(labels[...,4:14],[3,4,5,9,10]).sum(-1)>=2)
    cells = np.floor(points*2+[100,100,10]).astype(np.int32)
    cells = cells[((cells[:,:2]>=0)&(cells[:,:2]<200)).all(1)&(cells[:,2]>=8)&(cells[:,2]<=11)]
    hit = np.zeros((200,200),np.uint8)
    hit[cells[:,0],cells[:,1]] = 1
    def density(mask):
        return cv2.boxFilter(mask.astype('uint8'),-1,(3,3),normalize=False,borderType=cv2.BORDER_CONSTANT)
    previous = np.zeros_like(hit,bool)
    for i,mask in enumerate(columns):
        backed = (density(mask)>=2)&(density(mask&hit)>0)
        extra[i,...,8:12] |= (previous&backed)[...,None]
        previous = backed
    return extra


def geometric_support(labels,retained,points):
    """Independent review evidence. Do not change semantic or flow predictions."""
    band = labels[...,4:14]
    obstacles = np.isin(band,[1,*DYNAMIC_CLASS_IDS,8,15,16])
    cells = np.floor(points*2 + [100,100,10]).astype(np.int32)
    cells = cells[((cells[:,:2]>=0)&(cells[:,:2]<200)).all(1)&(cells[:,2]>=8)&(cells[:,2]<=11)]
    hits = np.zeros((200,200,4),bool)
    hits[cells[:,0],cells[:,1],cells[:,2]-8] = True
    vertical = hits.sum(-1)>=2
    dense = cv2.boxFilter(vertical.astype('uint8'),-1,(3,3),normalize=False,borderType=cv2.BORDER_CONSTANT)
    confirmed = vertical & (dense>=2)
    # Include only currently measured heights, or a narrow one-cell margin
    # next to a supported obstacle with multiple adjacent occupied columns.
    strong = retained & (obstacles.sum(-1)>=2)
    neighbors = np.stack([cv2.boxFilter(s.astype('uint8'),-1,(3,3),normalize=False,
                                        borderType=cv2.BORDER_CONSTANT) for s in strong])
    extra = np.zeros_like(labels,dtype=bool)
    extra[...,8:12] = (confirmed[None,...,None] & hits) | (neighbors[...,None]>=3)
    return extra


def evaluate(frozen, audit_alerts=False, *, alternate=None,review=None,depth=DEPTH_SUPPORT,guard=GUARD_NEIGHBORS,
             edge=EDGE_GUARD,foliage=FOLIAGE_FILTER):
    """Read the offline manifest only after all replay outputs have been frozen."""
    import json
    from tools import evaluate_occupancy as occ
    from tools.forecasting import evaluation
    from tools.forecasting.flow_gt import AnnotationFlowIndex,FlowMetricsAccumulator
    from tools.train_temporal_4d import VerifiedAssetLoader,load_offline_window_targets
    from .experiment import DATA,SPLITS
    windows = json.loads((SPLITS/'validation_manifest.json').read_bytes())['windows']
    loader = VerifiedAssetLoader(AnnotationFlowIndex(DATA))
    totals = np.zeros((3,17,17),dtype=np.int64)
    metrics = FlowMetricsAccumulator()
    if audit_alerts:
        from .audit import corridor_counts, counts_for
        from .algorithms import evidence_score, conservative_alerts
        from .stream_features import sensors
        tables = sensors._load_nuscenes_sensor_tables(DATA)
        events = {'original':[], 'shifted':[]}
        candidates = {}
    tokens = []
    for window in windows:
        if window['status'] != 'ready':
            continue
        token = window['anchor_token']
        tokens.append(token)
        labels,flows = frozen[token]
        if audit_alerts:
            points,_,_ = sensors._load_lidar_and_cams(tables,token,DATA,cam_names=())
            support = evidence_score(labels,points)
            retained = conservative_alerts(labels,support)
            if depth:
                retained = depth_supported(labels,support,retained,guard,edge,foliage)
            extra = (persistent_margin(labels,retained,points) if PERSISTENT_MARGIN else
                     vehicle_margin(labels,retained) if VEHICLE_MARGIN else
                     geometric_support(labels,retained,points) if GEOMETRY else None)
            if alternate is not None:
                other = alternate[token]
                score = evidence_score(other,points)
                keep = conservative_alerts(other,score)
                if depth:
                    keep = depth_supported(other,score,keep,guard,edge,foliage)
                # Preserve evidence from a narrower radar neighborhood for
                # review, without changing primary motion or raw occupancy.
                fallback = np.isin(other,[1,*DYNAMIC_CLASS_IDS,8,15,16]) & keep[...,None]
                extra = fallback if extra is None else (extra|fallback)
            proposed = review(token,labels,points) if review else {}
            if candidates and candidates.keys()!=proposed.keys():
                raise ValueError('Inconsistent review policies')
            for name,mask in proposed.items():
                if mask.shape!=labels.shape or mask.dtype!=bool:
                    raise ValueError('Invalid review mask')
                candidates.setdefault(name,{'original':[], 'shifted':[]})
            ego = sensors._estimate_ego_velocity_xy(window,loader.flow_index)
        targets,gt,tracks = load_offline_window_targets(window,loader)
        metrics.update(dense_flow(flows),gt,tracks,pred_occ_horizons=labels)
        for h,target in enumerate(targets):
            totals[h] += evaluation.statistics(labels[h],target.labels,target.in_bounds,target.known)
            if audit_alerts:
                truth = np.where(target.in_bounds & target.known,target.labels,255)
                for offset in (0.,-7.,-3.5,3.5,7.):
                    row = corridor_counts(labels[h],truth,ego,.5*(h+1),retained[h],offset,
                                          evidence=None if extra is None else extra[h])
                    events['shifted' if offset else 'original'].append(
                        dict(row,token=token,horizon=h+1,offset=offset))
                    for name,mask in proposed.items():
                        alternative = corridor_counts(labels[h],truth,ego,.5*(h+1),
                            np.zeros_like(retained[h]),offset,evidence=mask[h])
                        candidates[name]['shifted' if offset else 'original'].append(
                            dict(alternative,token=token,horizon=h+1,offset=offset))
    result = dict(tokens=tokens, flow=metrics.summarize(), occupancy=[occ.summarize(r) for r in totals])
    if audit_alerts:
        if candidates:
            result['review'] = {name:{key:dict(priority=counts_for(rows,'priority_event'),events=rows)
                                      for key,rows in groups.items()} for name,groups in candidates.items()}
        result['alerts'] = {key:dict(raw=counts_for(rows,'event'),priority=counts_for(rows,'priority_event'),
                                    events=rows) for key,rows in events.items()}
    return result
