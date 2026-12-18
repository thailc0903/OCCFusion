"""Offline pseudo-labels. Inputs are resized to 320x180 by the shared decoder."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.transform import Rotation
from tools.urban_lab.video import residual
from tools.drone_stream.fusion import SHAPE, OFFSET, carve
from .reconstruct_video_4d import _load_frames, rts_kalman_smooth_2d

DYNAMIC = (2,3,4,5,6,7,9,10)


def project(uv, K, pose):
    rays = np.c_[uv,np.ones(len(uv))] @ np.linalg.inv(K).T @ pose[:3,:3].T
    depth = -pose[2,3]/np.minimum(rays[:,2],-1e-7)
    return rays*depth[:,None]+pose[:3,3], depth


def odometry(prev, gray, K, pose):
    if prev is None:
        return pose, False
    a = cv2.goodFeaturesToTrack(prev,400,.01,5)
    if a is None or len(a)<12:
        return pose, False
    b,ok,_ = cv2.calcOpticalFlowPyrLK(prev,gray,a,None)
    back,good,_ = cv2.calcOpticalFlowPyrLK(gray,prev,b,None)
    xyz,z = project(a[:,0],K,pose)
    keep = ((ok & good).ravel()>0)&(np.linalg.norm(back[:,0]-a[:,0],axis=1)<1)&(z<60)
    if keep.sum()<12:
        return pose, False
    success,r,t,idx = cv2.solvePnPRansac(xyz[keep],b[keep,0],K,None,reprojectionError=2.5,
                                         flags=cv2.SOLVEPNP_EPNP)
    if not success or len(idx)<max(10,.5*keep.sum()):
        return pose, False
    new = np.eye(4)
    new[:3,:3] = cv2.Rodrigues(r)[0].T
    new[:3,3] = -new[:3,:3]@t.ravel()
    if not (0.5*pose[2,3]<new[2,3]<1.5*pose[2,3] and np.linalg.norm(new[:3,3]-pose[:3,3])<15):
        return pose, False
    return new, True


def reconstruct(frames, K, height, pitch, dt, masks=None, depth=None,*,trajectory=None):
    if not len(frames) or not np.isfinite([height,pitch,dt]).all() or min(height,dt)<=0:
        raise ValueError('Invalid sequence or scale')
    shape = (len(frames),*frames[0].shape[:2])
    if masks is not None and (masks.shape!=shape or masks.dtype!=np.uint8 or masks.max()>16):
        raise ValueError('Expected uint8 class IDs 0..16 per pixel')
    if depth is not None and (depth.shape!=shape or not np.isfinite(depth).all() or depth.min()<=0):
        raise ValueError('Expected positive relative optical depth')
    pose = np.eye(4)
    pose[:3,:3] = Rotation.from_euler('x',-90-pitch,degrees=True).as_matrix()
    pose[2,3] = height
    grays = [cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in frames]
    tracks,active,poses = [],[],[]
    odds = np.zeros(SHAPE,'f')
    labels = np.zeros(SHAPE,'uint8')
    y,x = np.mgrid[:shape[1]:4,:shape[2]:4]
    uv = np.c_[x.ravel(),y.ravel()]
    for i,gray in enumerate(grays):
        prev = grays[i-1] if i else None
        pose,ok = odometry(prev,gray,K,pose) if trajectory is None else trajectory[i]
        poses.append(dict(world_from_camera=pose.tolist(),pnp=ok))
        a,_ = residual(prev,gray)
        b,_ = residual(grays[i+1] if i+1<len(grays) else None,gray)
        motion = ((a>24)|np.isnan(a))&((b>24)|np.isnan(b))&(np.isfinite(a)|np.isfinite(b))
        if masks is None:
            rgb = frames[i].astype(float)
            sem = np.where(rgb[...,1]>1.2*rgb[...,[0,2]].max(-1),16,11).astype('uint8')
            mask = cv2.morphologyEx(motion.astype('uint8'),cv2.MORPH_CLOSE,np.ones((5,5),'uint8'))
            _,components,stats,_ = cv2.connectedComponentsWithStats(mask)
            for j,(_,_,w,h,area) in enumerate(stats[1:],1):
                if 15<=area<gray.size*.15:
                    sem[components==j] = 7 if h>1.4*w else 4
        else:
            sem = masks[i]
        pts,z = project(uv,K,pose)
        cls = sem[y,x].ravel()
        if depth is not None:
            rel = depth[i,y,x].ravel()
            ground = (cls==11)&(z<60)
            if ground.sum()>=10:
                scaled = rel*np.median(z[ground]/rel[ground])
                pts = pose[:3,3]+(pts-pose[:3,3])*(scaled/z)[:,None]
                z = scaled
        valid = (z<75)&~np.isin(cls,(0,*DYNAMIC))
        odds += carve(pts[valid],pose[:3,3])
        cell = np.floor(pts*2+OFFSET).astype(int)
        valid &= ((cell>=0)&(cell<SHAPE)).all(1)
        labels[tuple(cell[valid].T)] = cls[valid]
        detections = []
        for c in DYNAMIC:
            _,_,stats,_ = cv2.connectedComponentsWithStats((sem==c).astype('uint8'))
            for u,v,w,h,area in stats[1:]:
                if area<6:
                    continue
                p,d = project(np.array([[u+w/2,v+h-1]]),K,pose)
                if d[0]<70:
                    detections.append((c,p[0,:2]))
        cost = np.array([[np.linalg.norm(tracks[j][-1][2]-p) if tracks[j][-1][1]==c else 1e6
                          for c,p in detections] for j in active]).reshape(len(active),len(detections))
        matches = {b:active[a] for a,b in zip(*linear_sum_assignment(cost)) if cost[a,b]<1+25*dt}
        active = []
        for k,(c,p) in enumerate(detections):
            if k not in matches:
                matches[k] = len(tracks)
                tracks.append([])
            active.append(matches[k])
            tracks[active[-1]].append((i,c,p))
    labels[odds<=0] = 0
    gaussians,flow = [],[]
    for j,track in enumerate(tracks):
        xy = np.stack([p for _,_,p in track])
        pos,vel = rts_kalman_smooth_2d(xy,dt) if len(track)>1 else (xy,np.zeros_like(xy))
        for (i,c,_),p,v in zip(track,pos,vel):
            vru = c in (2,6,7)
            gaussians.append(dict(frame=i,track=j,label=c,layer='vru' if vru else 'rigid',
                                  mean=[*p.tolist(),.8],sigma=[.35,.35,.75] if vru else [1.,2.,.8]))
            flow.append([i,j,c,*p,*v])
            if i==len(frames)-1:
                x0,y0 = np.floor(p*2+100).astype(int)
                if min(x0,y0)>=0 and max(x0,y0)<200:
                    labels[x0,y0,3:6] = c
    return labels,odds,gaussians,np.asarray(flow,float).reshape(-1,7),poses


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--video')
    p.add_argument('--frames-dir')
    p.add_argument('--nuscenes-scene',default='scene-0103')
    p.add_argument('--dataroot',default='data/nuscenes')
    p.add_argument('--max-frames',type=int,default=16)
    p.set_defaults(frame_stride=1)
    p.add_argument('--out-dir',type=Path,default=Path('work/video-v3'))
    p.add_argument('--height',type=float,required=True)
    p.add_argument('--pitch',type=float,default=0.)
    p.add_argument('--fps',type=float,required=True)
    p.add_argument('--intrinsics',nargs=4,type=float,required=True,metavar=('FX','FY','CX','CY'))
    p.add_argument('--labels')
    p.add_argument('--depth')
    args = p.parse_args()
    frames,source = _load_frames(args)
    fx,fy,cx,cy = args.intrinsics
    if min(fx,fy)<=0 or not np.isfinite(args.intrinsics).all() or args.fps<=0:
        p.error('Invalid intrinsics or frame rate')
    K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    labels,odds,g,flow,poses = reconstruct(frames,K,args.height,args.pitch,1/args.fps,
        np.load(args.labels) if args.labels else None,np.load(args.depth) if args.depth else None)
    out = args.out_dir
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'occupancy.npz',labels=labels,static_log_odds=odds)
    np.savez_compressed(out/'flow_4d.npz',frame_track_class_x_y_vx_vy=flow)
    (out/'gaussians_3d.json').write_text(json.dumps(g))
    summary = dict(source=source,frames=len(frames),pnp_updates=sum(r['pnp'] for r in poses),
                   pseudo=True,analysis_only_no_vehicle_control=True,downstream_allowed=False,
                   intrinsics=args.intrinsics,fps=args.fps,provider=args.labels or 'motion_shape_proxy',
                   depth=args.depth or 'plane')
    (out/'summary.json').write_text(json.dumps(dict(summary,poses=poses)))
    print(summary)


if __name__=='__main__':
    main()
