"""Causal component tracking. Coordinates in metres, t in seconds."""
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from . import stream_flow as flow


def ctrv(p,v,omega,t):
    angle = omega*t
    a = t*np.sinc(angle/np.pi)
    b = t*np.sin(angle/2)*np.sinc(angle/(2*np.pi))
    return p+a*v+b*np.array([-v[1],v[0]])


def tangent(radar,track,ray):
    norm = np.linalg.norm(ray)
    if norm<1:
        return radar
    u = ray/norm
    residual = track-radar
    gain = .65 if np.linalg.norm(track)<4 else .35
    return radar+gain*(residual-(residual@u)*u)


class Matcher:
    def __init__(self):
        self.tracks = []
        self.time = None

    def update(self,labels,radar,world,t):
        dt = 0 if self.time is None else t-self.time
        if not 0<dt<=.75:
            self.tracks = []
        self.time = t
        # Each component is measured in the current LiDAR frame.
        mask = cv2.LUT(labels.reshape(-1,16),np.pad(flow.DYNAMIC.astype('uint8'),(0,239)))
        bev = cv2.reduce(mask,1,cv2.REDUCE_MAX).reshape(200,200)
        _,cc,stats,centers = cv2.connectedComponentsWithStats(bev)
        detections = []
        R = world[:2,:2]
        for i in np.flatnonzero(stats[1:,4]>=3)+1:
            col,row,w,h,n = stats[i]
            x,y = np.where(cc[row:row+h,col:col+w]==i)
            ij = x+row,y+col
            hist = np.bincount(labels[ij].ravel(),minlength=17)*flow.DYNAMIC
            p = (centers[i,::-1]-99.5)*.5
            detections.append((p,R@p+world[:2,3],ij,hist.argmax(),n))
        cost = np.full((len(self.tracks),len(detections)),1e6)
        for i,(x,P,k,size,_) in enumerate(self.tracks):
            for j,(_,pos,_,kind,n) in enumerate(detections):
                if kind==k and .4<n/size<2.5:
                    cost[i,j] = np.linalg.norm(pos-x[:2]-dt*x[2:])
        pairs = {j:i for i,j in zip(*linear_sum_assignment(cost)) if cost[i,j]<.6+12*dt}
        next_tracks,gaussians = [],[]
        speed = radar.copy()
        for j,(p,pos,ij,k,n) in enumerate(detections):
            v = np.median(radar[ij],axis=0)
            if j not in pairs:
                x,P,age = np.r_[pos,R@v],np.diag([.06,.06,25.,25.]),1
            else:
                old,P,_,_,age = self.tracks[pairs[j]]
                F = np.eye(4)
                F[:2,2:] = dt*np.eye(2)
                x = F@old
                P = F@P@F.T+np.diag([.01,.01,.4,.4])*dt
                K = P[:,:2]@np.linalg.inv(P[:2,:2]+.06*np.eye(2))
                x += K@(pos-x[:2])
                P -= K@P[:2]
                age+=1
                if age>=3 and .8<np.linalg.norm(x[2:])<18:
                    velocity = tangent(v,R.T@x[2:],p)
                    omega = 0.
                    if min(np.linalg.norm(old[2:]),np.linalg.norm(x[2:]))>1:
                        omega = np.clip(np.arctan2(old[2]*x[3]-old[3]*x[2],old[2:]@x[2:])/dt,-.6,.6)
                    speed[ij] = velocity
                    gaussians.append(dict(label=int(k),omega=float(omega),
                        xyz=[[*ctrv(p,velocity,omega,t).tolist(),.8] for t in (.5,1.,1.5)],
                        sigma=[float(np.sqrt(max(.01,P[a,a]))) for a in (0,1)]+[.75]))
            next_tracks.append((x,P,k,n,age))
        self.tracks = next_tracks
        return speed,gaussians


def evaluate():
    from .stream_features import sensors, DATA, rasterize
    from tools.forecasting.flow_gt import AnnotationFlowIndex
    from time import perf_counter
    tables = sensors._load_nuscenes_sensor_tables(DATA)
    index = AnnotationFlowIndex(DATA)
    root = Path('work/lab-next15/v12d')
    run = json.loads((root/'stream.json').read_bytes())
    if not flow.PERSISTENT_MARGIN or not flow.WEIGHTED_RADAR or flow.RADAR_SIGMA!=1.9:
        raise ValueError('Expected v12d flags')
    labels = np.load(root/'stream-labels.npy',mmap_mode='r')
    primary,narrow,base = {},{},{}
    scene = None
    times = []
    tracks = 0
    for row,a in zip(run['frames'],labels,strict=True):
        if row['scene']!=scene:
            scene = row['scene']
            matcher = Matcher()
        token = row['token']
        x = rasterize(tables,token)[0]
        world = index.global_from_lidar(token)
        t = tables['_sd_by_sample'][token]['LIDAR_TOP']['timestamp']/1e6
        broad = flow.radar_velocity(x,True,True)
        start = perf_counter()
        fused,gauss = matcher.update(a,broad,world,t)
        times.append(1000*(perf_counter()-start))
        tracks+=len(gauss)
        if token not in run['future']['tokens']:
            continue
        base[token] = flow.rollout(a,x,speed=broad)
        primary[token] = flow.rollout(a,x,speed=fused)
        velocity = flow.radar_velocity(x,True,True,kernel=cv2.getGaussianKernel(7,1.55,cv2.CV_32F))
        narrow[token] = flow.rollout(a,x,speed=velocity)[0]
    result = dict(control=flow.evaluate(base,True),dual=flow.evaluate(base,True,alternate=narrow),
                  v4=flow.evaluate(primary,True,alternate=narrow),
                  gaussians=tracks,matcher_p95_ms=float(np.percentile(times,95)),downstream_allowed=False)
    if result['control']['flow']!=run['future']['flow']:
        raise ValueError('Control flow mismatch')
    Path('work/v4/flow.json').write_text(json.dumps(result,allow_nan=False))
    for key in ('control','dual','v4'):
        print(key,result[key]['flow']['pooled_dynamic_epe_mps'],result[key]['alerts']['shifted']['priority'])


if __name__=='__main__':
    evaluate()
