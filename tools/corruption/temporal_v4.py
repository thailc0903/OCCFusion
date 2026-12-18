"""Inverse SE(3) sampling in native voxel centres; motion is forward, in source axes."""
from collections import deque
import numpy as np


def warp(z,source,target,dt,velocity=None,offset=(100,100,10)):
    transform = np.linalg.solve(source,target)
    xyz = np.indices(z.shape[:3],dtype='f').reshape(3,-1)
    origin = np.asarray(offset)[:,None]-.5
    coords = transform[:3,:3]@(xyz-origin)+2*transform[:3,3:4]+origin
    if velocity is not None:
        speed = np.asarray(velocity)
        if speed.shape!=(*z.shape[:2],2) or not np.isfinite(speed).all():
            raise ValueError('Invalid source velocity')
        idx = np.rint(coords[:2]).astype(int)
        v = speed[idx[0].clip(0,len(z)-1),idx[1].clip(0,z.shape[1]-1)]
        displaced = coords.copy()
        displaced[:2] -= 2*dt*v.T
        # Apply motion only to dynamic source columns. Static evidence must
        # never be dragged along by a nearby radar return.
        if z.shape[-1]==17:
            moving = np.isin(z.argmax(-1),(2,3,4,5,6,7,9,10))
            def sample(c):
                return moving[tuple(np.rint(c).astype(int).clip(0,np.array(z.shape[:3])[:,None]-1))]
            dynamic = sample(displaced)
            vacated = sample(coords)&~dynamic
            coords[:,dynamic] = displaced[:,dynamic]
            coords[:,vacated] = -1
        else:
            coords = displaced
    valid = ((coords>=0)&(coords<=np.asarray(z.shape[:3])[:,None]-1)).all(0)
    ii = tuple(np.rint(coords[:,valid]).astype(int))
    out = np.zeros_like(z)
    out.reshape(-1,z.shape[-1])[valid] = z[ii]
    return out,valid.reshape(z.shape[:3])


class History:
    def __init__(self):
        self.frames = deque(maxlen=2)

    def update(self,z,pose,us,scene,velocity=None):
        if self.frames and (scene!=self.frames[-1][0] or us-self.frames[-1][1]>750000):
            self.frames.clear()
        if self.frames and us<=self.frames[-1][1]:
            raise ValueError('Non-causal update')
        odds = z-z[...,:1]
        total = odds.copy()
        weights = np.ones(z.shape[:3],'f')
        for _,stamp,source,old,speed in self.frames:
            dt = (us-stamp)/1e6
            aligned,valid = warp(old,source,pose,dt,speed)
            w = np.exp(-dt/.5)*valid
            total += aligned*w[...,None]
            weights += w
        self.frames.append((scene,us,pose.copy(),odds,None if velocity is None else velocity.copy()))
        return total/weights[...,None]


def teacher_odds(labels,confidence):
    """Reconstruct a 17-way distribution from a top-1 cache and uniform remainder."""
    p = np.asarray(confidence,'f').clip(1/17,.9999)
    odds = np.zeros((*labels.shape,17),'f')
    np.put_along_axis(odds,labels[...,None].astype(int),np.log(16*p/(1-p))[...,None],-1)
    return odds


def merge_teacher(student,teacher,src,dst,age_s,velocity):
    if not 0<=age_s<=1.5:
        raise ValueError('Teacher outside causal window')
    prior,valid = warp(teacher,src,dst,age_s,velocity)
    return student+.3*np.exp(-age_s)*prior*valid[...,None]


def evaluate():
    from tools.urban_lab.experiment import (SPLITS,DATA,GT,VerifiedAssetLoader,AnnotationFlowIndex,sensors)
    from tools.urban_lab.stream_features import rasterize
    from tools.urban_lab.stream_flow import radar_velocity
    from tools.evaluate_occupancy import confusion_statistics,summarize
    from pathlib import Path
    import json
    tables = sensors._load_nuscenes_sensor_tables(DATA)
    loader = VerifiedAssetLoader(AnnotationFlowIndex(DATA))
    windows = json.loads((SPLITS/'validation_manifest.json').read_bytes())['windows']
    total = {k:[] for k in ('single','history','delayed')}
    for w in windows:
        if w['status']!='ready':
            continue
        h = History()
        for row in w['history'][-3:]:
            token = row['sample_token']
            us = row['reference_timestamp_us']
            if us>w['input_cutoff_us']:
                raise ValueError('Future leakage')
            pose = loader.flow_index.global_from_lidar(token)
            labels,confidence,_ = loader.load_cached_frame(row)
            odds = teacher_odds(labels,confidence)
            velocity = radar_velocity(rasterize(tables,token)[0],True,True,weighted=True)
            if token==w['anchor_token']:
                _,stamp,src,previous,speed = h.frames[-1]
                delayed = merge_teacher(odds,previous,src,pose,(us-stamp)/1e6,speed)
            fused = h.update(odds,pose,us,w['scene'],velocity)
        if token!=w['anchor_token']:
            raise ValueError('Unordered window')
        gt = sensors._load_anchor_gt(tables,token,GT)
        for key,pred in [('single',labels),('history',fused.argmax(-1)),('delayed',delayed.argmax(-1))]:
            total[key].append(confusion_statistics(pred,gt))
    result = {k:summarize(sum(v))['semantic_miou'] for k,v in total.items()}
    result.update(windows=len(total['single']),downstream_allowed=False)
    Path('work/v4/temporal.json').write_text(json.dumps(result))
    print(result)


if __name__=='__main__':
    evaluate()
