"""Persistent toroidal coordinates. Only newly exposed strips are cleared."""
import numpy as np
from .fusion import SHAPE


class RollingGrid:
    def __init__(self,shape=SHAPE):
        self.data = np.zeros(shape,'f')
        self.center = np.zeros(2,dtype=int)

    def shift(self,xy):
        target = np.rint(np.asarray(xy)*2).astype(int)
        for axis,delta in enumerate(target-self.center):
            if not delta:
                continue
            n = self.data.shape[axis]
            if abs(delta)>=n:
                self.data.fill(0)
                break
            a = min(self.center[axis],target[axis])
            np.swapaxes(self.data,0,axis)[np.arange(a,a+abs(delta))%n] = 0
        self.center = target

    def view(self):
        return np.roll(self.data,-self.center,axis=(0,1))

    def commit(self,local):
        self.data[:] = np.roll(local,self.center,axis=(0,1))

    def local(self,frame):
        self.shift(frame['origin'][:2])
        shift = np.r_[self.center*.5,0.]
        out = dict(frame,origin=frame['origin']-shift)
        for key in ('lidar','radar','car','lidar_origins','radar_origins'):
            if key in frame:
                out[key] = frame[key].copy()
                out[key][:,:3] -= shift
        if 'camera' in frame:
            image,K,T = frame['camera']
            T = T.copy()
            T[:3,3] -= shift
            out['camera'] = image,K,T
        if 'boxes' in frame:
            out['boxes'] = [dict(b,translation=(b['translation']-shift).tolist()) for b in frame['boxes']]
        return out
