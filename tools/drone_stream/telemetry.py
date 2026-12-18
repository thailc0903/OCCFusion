"""One sensor per JSON record. Sensor coordinates must already be in body axes."""
from collections import defaultdict,deque
import base64
import io
import json
try:
    from orjson import loads as parse_packet
except ImportError:
    parse_packet = json.loads
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from PIL import Image

WINDOW = 150_000
KINDS = ('pose','camera','lidar','radar','car','boxes')


def array(value,shape):
    data = np.asarray(value,dtype=np.float64)
    if data.shape!=shape or not np.isfinite(data).all():
        raise ValueError('Invalid sensor dimensions or values')
    return data


def decode(line):
    if len(line)>4_000_000:
        raise ValueError('Oversize frame')
    row = line if isinstance(line,dict) else parse_packet(line)
    if not isinstance(row,dict) or row.get('v')!=3 or row.get('kind') not in KINDS:
        raise ValueError('Invalid telemetry version or sensor')
    k = row['kind']
    for field in ('seq','us'):
        if type(row.get(field)) is not int or not 0<=row[field]<2**53:
            raise ValueError('Invalid clock')
    if k=='pose':
        q = array(row['xyzw'],(4,))
        if abs(np.linalg.norm(q)-1)>.01:
            raise ValueError('Non-unit quaternion')
        data = (array(row['xyz'],(3,)),Rotation.from_quat(q),array(row['gyro'],(3,)))
        if np.abs(data[0]).max()>10000 or np.abs(data[2]).max()>100:
            raise ValueError('Expected local coordinates and gyro in rad/s')
    elif k=='boxes':
        if not isinstance(row['boxes'],list) or len(row['boxes'])>256:
            raise ValueError('Invalid box count')
        data = []
        for box in row['boxes']:
            if not isinstance(box,dict) or not isinstance(box.get('detection_name'),str):
                raise ValueError('Invalid object')
            score = float(box['detection_score'])
            if not 0<=score<=1:
                raise ValueError('Invalid confidence')
            data.append(dict(detection_name=box['detection_name'],detection_score=score,
                             translation=array(box['translation'],(3,)).tolist(),
                             velocity=array(box['velocity'],(2,)).tolist()))
    elif k=='camera':
        with Image.open(io.BytesIO(base64.b64decode(row['jpeg'],validate=True))) as im:
            if im.format!='JPEG' or im.width>1920 or im.height>1080 or min(im.size)<2:
                raise ValueError('Invalid JPEG')
            image = np.asarray(im.convert('RGB'))
        K = array(row['K'],(3,3))
        T = array(row['body_from_camera'],(4,4))
        R = T[:3,:3]
        if (min(K[0,0],K[1,1])<=0 or not np.allclose(K[2],[0,0,1])
                or not np.allclose(T[3],[0,0,0,1]) or not np.allclose(R.T@R,np.eye(3),atol=1e-4)
                or np.linalg.det(R)<.999):
            raise ValueError('Invalid calibration')
        data = image,K,T
    else:
        n = {'lidar':5,'radar':7,'car':3}[k]
        if 'xyz_cm' in row:
            if 'points' in row or 'points_f64le' in row:
                raise ValueError('Ambiguous point representation')
            xyz = np.frombuffer(base64.b64decode(row['xyz_cm'],validate=True),dtype='<i2').reshape(-1,3)
            if not 0<len(xyz)<=40000:
                raise ValueError('Invalid cloud size')
            aux = np.frombuffer(base64.b64decode(row['aux'],validate=True),dtype='<f4').reshape(len(xyz),n-3)
            if not np.isfinite(aux).all():
                raise ValueError('Invalid point fields')
            data = np.column_stack((xyz*.01,aux))
        elif 'points_f64le' in row:
            synced = row.get('synchronous',False)
            payload = row['points_f64le']
            if ('points' in row or type(synced)!=bool or (synced and k=='car') or
                    not isinstance(payload,str) or len(payload)>3000000):
                raise ValueError('Invalid packed point schema')
            data = np.frombuffer(base64.b64decode(payload,validate=True),dtype='<f8').reshape(-1,n-int(synced))
            if not 0<len(data)<=40000 or not np.isfinite(data).all():
                raise ValueError('Invalid packed cloud')
            if synced:
                data = np.column_stack((data,np.zeros(len(data))))
        else:
            if not isinstance(row['points'],list) or not 0<len(row['points'])<=40000:
                raise ValueError('Invalid cloud size')
            data = array(row['points'],(len(row['points']),n))
        if k!='car' and ((data[:,-1]>0)|(data[:,-1]<-WINDOW)).any():
            raise ValueError('Scan offset outside causal window')
        if np.abs(data[:,:3]).max()>1000:
            raise ValueError('Point outside local frame')
        if k=='radar' and np.abs(data[:,3:6]).max()>500:
            raise ValueError('Invalid Doppler speed')
        if k=='lidar' and ((data[:,3]<0)|(data[:,3]>1)).any():
            raise ValueError('Expected reflectance in [0,1]')
    return k,row['seq'],row['us'],data


class CausalTelemetryRingBuffer:
    def __init__(self):
        self.rows = defaultdict(lambda:deque(maxlen=128))
        self.last = -1
        self.counters = defaultdict(int)

    def push(self,line):
        k,seq,t,data = decode(line)
        if t<=self.last-WINDOW or any(s==seq for _,s,_ in self.rows[k]):
            self.counters['rejected']+=1
            return
        self.rows[k].append((t,seq,data))
        while self.rows[k] and self.rows[k][0][0]<self.last-WINDOW:
            self.rows[k].popleft()

    def anchor(self,t):
        if t<=self.last:
            raise ValueError('Non-monotonic anchor')
        packets = {}
        for k in KINDS:
            valid = sorted((r for r in self.rows[k] if t-WINDOW<=r[0]<=t),key=lambda r:r[:2])
            if valid:
                packets[k] = valid
        if 'pose' not in packets or not any(k in packets for k in ('lidar','radar','camera')):
            return None
        poses = dict((u,d) for u,_,d in packets['pose'])
        times = np.array(list(poses))
        xyz = rotations = interp = None
        exact = {}

        def pose(stamps):
            nonlocal interp,xyz,rotations
            stamps = np.atleast_1d(stamps)
            if stamps.min()<times[0]:
                raise ValueError('Pose history unavailable')
            if len(stamps)==1 and stamps[0] in poses:
                stamp = stamps[0]
                if stamp not in exact:
                    pos,rot,_ = poses[stamp]
                    exact[stamp] = pos[None],Rotation.from_quat(rot.as_quat()[None])
                return exact[stamp]
            if xyz is None:
                xyz = np.stack([r[0] for r in poses.values()])
                rotations = Rotation.from_quat([r[1].as_quat() for r in poses.values()])
            if len(times)>1 and interp is None:
                interp = Slerp(times,rotations)
            pos = np.stack([np.interp(stamps,times,a) for a in xyz.T],1)
            rot = interp(np.minimum(stamps,times[-1])) if interp else Rotation.from_quat(
                np.broadcast_to(rotations[0].as_quat(),(len(stamps),4)).copy())
            dt = np.maximum(stamps-times[-1],0)[:,None]/1e6
            if len(times)>1:
                pos += dt*(xyz[-1]-xyz[-2])*1e6/(times[-1]-times[-2])
            return pos,rot*Rotation.from_rotvec(dt*poses[times[-1]][2])

        pos,rot = pose(t)
        out = dict(us=t,origin=pos[0],rotation=rot[0],ages={},sequence=max(v[-1][1] for v in packets.values()))
        for k,rows in packets.items():
            u,seq,data = rows[-1]
            if k=='pose':
                out['ages'][k] = t-u
                continue
            if k in ('car','boxes'):
                out[k] = data
            elif k=='camera':
                if u<times[0]:
                    continue
                p,r = pose(u)
                world = np.eye(4)
                world[:3,:3],world[:3,3] = r[0].as_matrix(),p[0]
                out[k] = data[0],data[1],world@data[2]
            else:
                if u>=times[0] and not data[:,-1].any():
                    selected = np.array([u])
                else:
                    stamps = u+data[:,-1]
                    valid = stamps>=times[0]
                    if not valid.any():
                        continue
                    data = data[valid]
                    selected = stamps[valid]
                # Synchronous frames share a single rotation for the whole scan.
                # Keep per-return SLERP for spinning LiDAR and staggered radar.
                p,r = pose(selected[:1] if np.all(selected==selected[0]) else selected)
                out[k] = np.column_stack((r.apply(data[:,:3])+p,
                       r.apply(data[:,3:6]) if k=='radar' else data[:,3]))
                out[k+'_origins'] = np.broadcast_to(p,(len(data),3))
            out['ages'][k] = t-u
        if not any(k in out for k in ('camera','lidar','radar')):
            return None
        self.last = t
        return out


class GravityAlignedGroundProjector:
    """RANSAC near-horizontal planes followed by a scalar Kalman update."""
    def __init__(self):
        self.ground = None
        self.variance = 1.
        self.rng = np.random.default_rng(42)

    def update(self,cloud):
        self.variance += .0025
        if len(cloud)>=12:
            pts = cloud[:,:3]
            pts = pts[pts[:,2]<=np.quantile(pts[:,2],.55)]
            pts = pts[::max(1,len(pts)//1024)]
            a,b,c = pts[self.rng.integers(len(pts),size=(3,48))]
            normals = np.cross(b-a,c-a)
            normals /= np.maximum(1e-8,np.linalg.norm(normals,axis=1,keepdims=True))
            h = (a*normals).sum(1)
            votes = (np.abs(pts@normals.T-h)<.16).sum(0)*(abs(normals[:,2])>.96)
            i = votes.argmax()
            if votes[i]>=max(6,len(pts)*.3):
                measurement = h[i]/normals[i,2]
                if self.ground is None:
                    self.ground = measurement
                gain = self.variance/(self.variance+.04)
                self.ground += gain*(measurement-self.ground)
                self.variance *= 1-gain
        return self.ground
