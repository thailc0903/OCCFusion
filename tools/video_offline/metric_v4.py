"""Offline epipolar motion with known ground scale. GT is read after reconstruction."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .metric_v3 import reconstruct, project, odometry, _load_frames
from tools.drone_stream.fusion import OFFSET


def step(a,b,K,pose,history):
    features = cv2.goodFeaturesToTrack(a,800,.008,4)
    if features is None or len(features)<15:
        return None
    f,ok,_ = cv2.calcOpticalFlowPyrLK(a,b,features,None)
    if f is None:
        return None
    back,valid,_ = cv2.calcOpticalFlowPyrLK(b,a,f,None)
    if back is None:
        return None
    mask = ((ok&valid).ravel()>0)&(np.linalg.norm(back[:,0]-features[:,0],axis=1)<.8)
    x,y = features[mask,0],f[mask,0]
    if len(x)<15 or np.median(np.linalg.norm(x-y,axis=1))<.3:
        return None
    E,inlier = cv2.findEssentialMat(x,y,K,method=cv2.RANSAC,prob=.999,threshold=.8)
    if E is None or E.shape!=(3,3):
        return None
    n,R,t,good = cv2.recoverPose(E,x,y,K,mask=inlier)
    if n<15:
        return None
    xyz,d = project(x,K,pose)
    ground = (good.ravel()>0)&(x[:,1]>.60*a.shape[0])&(d>1)&(d<35)
    if ground.sum()<6:
        return None
    q = np.c_[y[ground],np.ones(ground.sum())]@np.linalg.inv(K).T
    points = (xyz[ground]-pose[:3,3])@pose[:3,:3]@R.T
    u = np.cross(q,t.ravel())
    v = np.cross(q,points)
    scale = -(u*v).sum(1)/np.maximum((u*u).sum(1),1e-9)
    scale = scale[(scale>.01)&(scale<15)]
    if len(scale)<5:
        return None
    m = np.median(scale)
    if np.median(abs(scale-m))>.5*m:
        return None
    new = pose.copy()
    new[:3,:3] = pose[:3,:3]@R.T
    new[:3,3] -= new[:3,:3]@t.ravel()*np.median(history[-2:]+[m])
    if abs(new[2,3]-pose[2,3])>.5*pose[2,3]:
        return None
    history.append(m)
    return new


def trajectory(frames,K,height,pitch):
    pose = np.eye(4)
    pose[:3,:3] = Rotation.from_euler('x',-90-pitch,degrees=True).as_matrix()
    pose[2,3] = height
    gray = [cv2.cvtColor(f,cv2.COLOR_RGB2GRAY) for f in frames]
    rows,methods,history = [(pose,False)],['anchor'],[]
    for a,b in zip(gray,gray[1:]):
        estimate = step(a,b,K,pose,history)
        if estimate is None:
            pose,ok = odometry(a,b,K,pose)
            methods.append('pnp' if ok else 'hold')
        else:
            pose,ok = estimate,True
            methods.append('essential')
        rows.append((pose.copy(),ok))
    # Offline quadratic pose-chain smoothing, fixed first camera, no GT alignment.
    A = np.diff(np.eye(len(rows)),n=2,axis=0)
    positions = np.array([p[:3,3] for p,_ in rows])
    L = np.eye(len(rows))+.15*A.T@A
    L[0] = np.eye(len(rows))[0]
    smooth = np.linalg.solve(L,positions)
    for (p,_),v in zip(rows,smooth):
        p[:3,3] = v
    return rows,methods


def score(poses,gt,labels,truth,world_from_lidar,K):
    from tools.evaluate_occupancy import BOUNDS
    aligned = gt[0]@np.linalg.inv(poses[0])@poses
    e = aligned[:,:3,3]-gt[:,:3,3]
    def rmse(x):
        return float(np.sqrt((x*x).sum(1).mean()))
    def rel(p):
        return (np.linalg.inv(p[:-1])@p[1:])[:,:3,3]
    result = dict(ATE_m=rmse(e),RPE_m=rmse(rel(aligned)-rel(gt)))
    if truth is None:
        raise ValueError('Missing final SurroundOcc target')
    vox = np.indices(truth.shape).reshape(3,-1).T
    xyz = (vox+.5)*.5+np.array(BOUNDS[:3])
    def transform(T):
        return xyz@T[:3,:3].T+T[:3,3]
    cam = transform(np.linalg.inv(gt[-1])@world_from_lidar)
    uv = cam@K.T
    inside = (cam[:,2]>.1)&(uv[:,0]>=0)&(uv[:,1]>=0)&(uv[:,0]<320*uv[:,2])&(uv[:,1]<180*uv[:,2])
    local = transform(poses[0]@np.linalg.inv(gt[0])@world_from_lidar)
    idx = np.floor(local*2+OFFSET).astype(int)
    valid = inside&(truth.ravel()!=255)&((idx>=0)&(idx<labels.shape)).all(1)
    p = labels[tuple(idx[valid].T)]>0
    y = truth.ravel()[valid]>0
    result.update(frustum_iou=float((p&y).sum()/(p|y).sum()) if y.any() else None,known=int(valid.sum()))
    return result


def main():
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group()
    group.add_argument('--video')
    group.add_argument('--frames-dir')
    p.add_argument('--nuscenes-scene',default='scene-0103')
    p.add_argument('--dataroot',type=Path,default=Path('data/nuscenes'))
    p.add_argument('--out-dir',type=Path,default=Path('work/v4/video'))
    p.add_argument('--height',type=float,default=1.5)
    p.add_argument('--pitch',type=float,default=0.)
    p.add_argument('--fps',type=float,default=2.)
    p.add_argument('--max-frames',type=int,default=16)
    p.add_argument('--intrinsics',nargs=4,type=float)
    p.add_argument('--labels')
    p.add_argument('--depth')
    p.add_argument('--models',type=Path)
    p.set_defaults(frame_stride=1)
    a = p.parse_args()
    mini = not (a.video or a.frames_dir)
    frames,source = _load_frames(a)
    if len(frames)<2 or a.height<=0 or a.fps<=0:
        p.error('Need two frames, positive height and fps')
    if mini:
        from tools.urban_lab.stream_features import sensors
        tables = sensors._load_nuscenes_sensor_tables(a.dataroot)
        root = a.dataroot/'v1.0-mini'
        samples = {s['token']:s for s in json.loads((root/'sample.json').read_bytes())}
        token = next(s['first_sample_token'] for s in json.loads((root/'scene.json').read_bytes()) if s['name']==a.nuscenes_scene)
        cams = []
        for i in range(len(frames)):
            sd = tables['_sd_by_sample'][token]['CAM_FRONT']
            if not (a.dataroot/sd['filename']).exists():
                raise ValueError('Missing camera frame')
            cams.append(sd)
            if i+1<len(frames):
                token = samples[token]['next']
        calib = tables['calibrated_sensor'][cams[0]['calibrated_sensor_token']]
        K = np.diag([320/cams[0]['width'],180/cams[0]['height'],1])@np.asarray(calib['camera_intrinsic'])
        a.height = calib['translation'][2]
    elif not a.intrinsics:
        p.error('Specify --intrinsics fx fy cx cy at 320x180')
    if a.intrinsics:
        fx,fy,cx,cy = a.intrinsics
        K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    if min(K[0,0],K[1,1])<=0 or not np.isfinite(K).all():
        p.error('Invalid calibration')
    masks = np.load(a.labels) if a.labels else None
    depth = np.load(a.depth) if a.depth else None
    if a.models:
        if a.labels or a.depth:
            p.error('Choose external arrays or local model directory')
        from .providers_v4 import predict
        masks,depth = predict(a.models,frames)
    cv2.setRNGSeed(12)
    path,methods = trajectory(frames,K,a.height,a.pitch)
    results = {}
    for key,traj in [('v3',None),('v4',path)]:
        cv2.setRNGSeed(12)
        grid,odds,gaussians,flow,poses = reconstruct(frames,K,a.height,a.pitch,1/a.fps,masks,depth,trajectory=traj)
        results[key] = (grid,np.asarray([r['world_from_camera'] for r in poses]),sum(r['pnp'] for r in poses))
    report = dict(source=source,K=K.tolist(),height=a.height,fps=a.fps,methods=methods,
                  poses=path_to_list(path),pseudo=True,analysis_only_no_vehicle_control=True,downstream_allowed=False)
    if mini:
        def world(sd):
            def matrix(k):
                r = tables[k][sd[k+'_token']]
                return sensors._se3(r['translation'],r['rotation'])
            return matrix('ego_pose')@matrix('calibrated_sensor')
        gt = np.stack([world(s) for s in cams])
        truth = sensors._load_anchor_gt(tables,token,a.dataroot/'occ_samples/nuscenes_occ/samples')
        lidar = world(tables['_sd_by_sample'][token]['LIDAR_TOP'])
        for key,(labels,est,n) in results.items():
            report[key] = dict(updates=n,**score(est,gt,labels,truth,lidar,K))
            print(key,report[key])
    a.out_dir.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.out_dir/'occupancy.npz',labels=grid,static_log_odds=odds)
    np.savez_compressed(a.out_dir/'flow_4d.npz',frame_track_class_x_y_vx_vy=flow)
    (a.out_dir/'gaussians_3d.json').write_text(json.dumps(gaussians))
    (a.out_dir/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False))


def path_to_list(path):
    return [p.tolist() for p,_ in path]


if __name__=='__main__':
    main()
