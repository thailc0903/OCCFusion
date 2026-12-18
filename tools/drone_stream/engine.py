"""Progressive mapping in a fixed 100 m local tangent frame."""
from concurrent.futures import ThreadPoolExecutor
import base64
import hashlib
import json
import os
import shutil
import struct
import uuid
import zlib
from pathlib import Path
from time import perf_counter
import cv2
import numpy as np
import torch

from .fusion import SHAPE,carve,compile_carve,camera_lift,scatter_vfe,air_ground,health
from .telemetry import GravityAlignedGroundProjector
from .safety import Safety,uncertainty,strata
from tools.urban_lab.stream_model import StreamNet,StreamSession,calibrate_head
from tools.urban_lab.stream_features import X,Y
from tools.urban_lab.stream_flow import rollout,radar_velocity

DEFAULT = Path('work/lab-next15/v12d/model.pt')
FAST_PNG = os.getenv('DRONE_V42_PNG')=='1'


def chunk(kind, payload=b''):
    content = kind+payload
    return struct.pack('>I',len(payload))+content+struct.pack('>I',zlib.crc32(content))


def palette(bgr):
    header = struct.pack('>IIBBBBB',200,200,8,3,0,0,0)
    colors = np.asarray(bgr,np.uint8).reshape(-1,3)[:,::-1].tobytes()
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',header)+chunk(b'PLTE',colors)


GEOMETRY = palette([[33,24,16],[87,65,39],[89,199,236]])
GAIN = palette([[0,0,0],[154,220,49]])
SEMANTIC = palette(cv2.applyColorMap(np.arange(17,dtype=np.uint8)*15,cv2.COLORMAP_TURBO))


def packed_map(pack,indices,header):
    # PLTE payload from the same header used by the immutable PNG.
    colors = header[41:-4]
    return base64.b64encode(bytes([len(colors)//3])+colors+pack(indices)).decode('ascii')


def png(indices,header):
    # One byte per column, preserving the original BGR LUT and orientation.
    rows = np.empty((200,201),'uint8')
    rows[:,0] = 0
    rows[:,1:] = indices.T[::-1]
    if FAST_PNG:
        from .png_v42 import encode
        payload = encode(rows)
    else:
        payload = zlib.compress(rows,1)
    return base64.b64encode(header+chunk(b'IDAT',payload)+chunk(b'IEND')).decode()


def columns(grid,op=cv2.REDUCE_MAX):
    return cv2.reduce(grid.reshape(-1,16),1,op).reshape(200,200)


def picture(grid):
    index = (columns(grid,cv2.REDUCE_MIN)<0).astype('uint8')
    index[columns(grid)>0] = 2
    return png(index,GEOMETRY)


def save(root,name,item):
    root.mkdir(exist_ok=True,parents=True)
    raw = json.dumps(item,allow_nan=False,sort_keys=True,separators=(',',':')).encode()
    temp = root/f'.{os.getpid()}-{name}'
    temp.write_bytes(raw)
    if name=='live.json' and 'publish_index' in item:
        if os.getenv('DRONE_V4_IPC')=='1' and len(raw)<=2000000:
            import mmap
            ring = root/'live-v4.ring'
            slot = item['publish_index']%8
            with os.fdopen(os.open(ring,os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600),'r+b') as f:
                if os.fstat(f.fileno()).st_size==0:
                    f.truncate(8*2004096)
                with mmap.mmap(f.fileno(),0) as pages:
                    start = slot*2004096
                    pages[start:start+16] = bytes(16)
                    pages[start+16:start+16+len(raw)] = raw
                    struct.pack_into('<QII',pages,start,temp.stat().st_mtime_ns,len(raw),zlib.crc32(raw))
        # A bounded journal of eight actual publications. Rename a hard link
        # so the cursor and content are identical to live.json on reconnect.
        stage = root/f'.{os.getpid()}-journal'
        try:
            os.link(temp,stage)
            stage.replace(root/f"recent-{item['publish_index']%8}.json")
        except OSError:
            # Filesystems without hard links still support latest-frame mode.
            stage.unlink(missing_ok=True)
    temp.replace(root/name)


class StreamNet3D:
    """Reuse the 24-channel student with a height-dependent RGB adapter."""
    def __init__(self,path,device,mirror=True):
        self.device = device
        ck = torch.load(path,map_location='cpu',weights_only=True)
        model = StreamNet(ck['spatial'],ck['lidar_gate'])
        model.load_state_dict(ck['state'])
        calibrate_head(model,.6,.35)
        self.mirror = device=='cuda' and mirror
        self.net = StreamSession(model,True,mirror,mirror) if device=='cuda' else model.eval()
        self.lift = None
        self.chromatic = os.getenv('DRONE_V4_CHROMA')=='1'
        if self.chromatic:
            values = json.loads(os.getenv('DRONE_V4_GAMMA','[0,0,0,0]'))
            self.gamma = torch.tensor(values,dtype=torch.float32,device=device)
            if self.gamma.shape!=(4,) or not torch.isfinite(self.gamma).all() or self.gamma.abs().max()>1:
                raise ValueError('Expected four bounded adapter coefficients')
        # Inference is serialized on one worker, as is the captured graph.
        self.raster = np.zeros((24,200,200),'f')
        self.forecast = None
        self.velocity = None
        from tools.urban_lab import stream_flow
        if (stream_flow.EXTENDED and stream_flow.SLOW_FILL and shutil.which('g++')
                and os.getenv('DRONE_NATIVE','1')=='1'):
            from tools.urban_lab.last_horizon import compile_forecast
            self.forecast = compile_forecast(all_steps=True)
            if stream_flow.WEIGHTED_RADAR and not any((stream_flow.RADAR_SHRINK,stream_flow.LOCAL_RADAR,
                                                        stream_flow.ADAPTIVE_RADAR,stream_flow.MOTION_GUARD)):
                self.velocity = self.forecast.velocity
        self.relative_gain = None
        self.gru_sha = None
        if device=='cuda' and os.environ.get('DRONE_CAPTURE','1')=='1':
            from .capture import LiftGraph
            residual = None
            checkpoint = os.getenv('DRONE_V4_GRU')
            if checkpoint:
                from tools.urban_lab.residual_v4 import MicroGRU
                residual = MicroGRU()
                if checkpoint!='zero':
                    payload = torch.load(checkpoint,map_location='cpu',weights_only=True)
                    if payload.get('format')=='relative_v41':
                        self.relative_gain = float(os.getenv('DRONE_V41_GAIN','1'))
                        if not 0<=self.relative_gain<=1:
                            raise ValueError('Expected gain in [0,1]')
                        payload = payload['state']
                    residual.load_state_dict(payload)
                    self.gru_sha = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
                residual = residual.eval().half().cuda()
            self.lift = LiftGraph(np.hypot(X,Y)/70,self.net,self.chromatic,getattr(self,'gamma',None),residual,
                                  priority=os.getenv('DRONE_V42_PRIORITY')=='1')
        elif os.getenv('DRONE_V4_GRU'):
            raise ValueError('Drone ConvGRU requires CUDA capture')
        self.sha = hashlib.sha256(path.read_bytes()).hexdigest()

    @torch.inference_mode()
    def predict(self,lidar,radar,camera,table=None,altitude=0):
        # Only Doppler channels are needed by the CPU rollout. Avoid copying
        # the voxel stack and projected RGB back across PCIe before inference.
        raster = self.raster
        raster[18:21].fill(0)
        if len(radar):
            ij = np.floor(radar[:,:2]*2+100).astype(int)
            ok = ((ij>=0)&(ij<200)).all(1)
            i,j = ij[ok].T
            raster[18,i,j] = 1
            raster[19:21,i,j] = (radar[ok,3:5].T/20).clip(-1,1)
        captured = self.lift and len(lidar)<=4096 and (camera is None or camera[0].shape==(180,320,3))
        speed = None
        self.residual = None
        if captured:
            x = self.lift.run(lidar,camera,raster,bool(len(radar)),wait=False)[0]
            speed = self.velocity(raster) if self.velocity else radar_velocity(raster,True,True)
            # WSL can defer waking a thread blocked on a GPU event for
            # tens of milliseconds. Yield between nonblocking completion checks.
            import time
            while not self.lift.ready.query():
                time.sleep(.00025)
            if self.lift.residual is not None:
                self.residual = self.lift.flow_host.numpy()
                if self.relative_gain is not None:
                    from tools.urban_lab.residual_v4 import apply_residual
                    correct = getattr(self.forecast,'relative',apply_residual)
                    updated = correct(speed,self.residual,self.relative_gain)
                    self.residual = updated-speed
                    speed = updated
                else:
                    speed = speed+self.residual
        else:
            if self.relative_gain is not None:
                raise ValueError('Frame outside ConvGRU capture budget')
            x = torch.zeros((24,200,200),device=self.device)
            voxels = scatter_vfe(lidar,self.device)
            # Ground height bin 3 maps to bin 7 of the vehicle checkpoint.
            x[4:16] = (voxels[...,:12]>0).permute(2,0,1)
            x[16] = voxels.amax(-1)
            x[17] = torch.from_numpy(np.hypot(X,Y)/70)
            if len(radar):
                x[18:21] = torch.from_numpy(raster[18:21])
                x[23] = 1
            if camera is not None:
                rgb,visible = camera_lift(*camera,self.device)
                weights = visible*(voxels+.05)
                color = (rgb*weights).sum(-1)/weights.sum(-1).clamp_min(.001)
                luma = color.new_tensor([.299,.587,.114])[:,None,None]
                x[21] = (color*luma).sum(0)
                x[22] = visible.any(-1)
                if self.chromatic:
                    from .capture import chroma
                    axis = (torch.arange(200,device=self.device)-99.5)*.5
                    x[:4] = chroma(color,rgb,weights,color.new_tensor(camera[2][:3,3]),axis,axis,self.gamma)
        self.uq = None
        if table is not None:
            inp = x[None]
            logits = (self.net.logits(inp.cuda().half()) if self.device=='cuda' else self.net(inp))[0]
            native = logits.argmax(-1).byte().cpu().numpy()
            # One representative height per column, first occupied bin or ground.
            view = native[...,4:]>0
            z = np.where(view.any(-1),view.argmax(-1),3)+4
            i,j = np.indices(z.shape)
            sample = logits[i,j,z].float().cpu().numpy()
            self.uq = uncertainty(sample[None],strata(np.stack((X,Y),-1),altitude),table)
        elif captured:
            native = self.lift.host.numpy().copy()
        elif self.device=='cuda':
            native = self.net.predict(x[None]).copy()
        else:
            native = self.net(x[None])[0].argmax(-1).byte().numpy()
        labels = np.zeros(SHAPE,np.uint8)
        labels[...,:12] = native[...,4:]
        if self.forecast and speed is not None:
            future,flow = self.forecast(labels,raster,speed)
        else:
            future,flow = rollout(labels,raster,True,True,propagate=True,diagonal=True,speed=speed)
        return native,labels,future,flow


class AsyncTeacher:
    """One in-flight keyframe. The provider returns registered binary log odds."""
    def __init__(self,provider):
        self.pool = ThreadPoolExecutor(1)
        self.provider = provider
        self.job = self.last = None
        self.validated = None

    def update(self,frame,*,defer_scale=False):
        t = frame['us']
        if self.job and self.job.done():
            self.last = self.job.result()
            self.job = None
        if self.job is None and (self.last is None or t-self.last[0]>=1_000_000):
            self.job = self.pool.submit(self.provider,frame)
        if self.last is not None:
            stamp,prior = self.last
            if 0<=t-stamp<=2_000_000 and prior.shape==SHAPE:
                if prior is not self.validated or prior.flags.writeable:
                    if not np.isfinite(prior).all():
                        return None
                    self.validated = prior if not prior.flags.writeable and prior.flags.owndata else None
                scale = np.exp((stamp-t)/1e6)
                if defer_scale and prior.dtype==np.float32 and prior.flags.c_contiguous:
                    return prior,scale
                return prior*scale
        return None


def cached_teacher(folder,token,ground):
    from functools import lru_cache

    @lru_cache(maxsize=1)
    def prior():
        if json.loads((folder/'metadata.json').read_bytes())['sample_token']!=token:
            raise ValueError('Teacher scene mismatch')
        with np.load(folder/'occupancy.npz') as data:
            p = np.clip(data['max_softmax_probability'].astype('f'),.5,.99)
            odds = np.log(p/(1-p))*np.where(data['labels']>0,1.,-1.)
        aligned = np.zeros(SHAPE,'f')
        shift = round(ground*2+7)
        for z in range(16):
            if 0<=z+shift<16:
                aligned[...,z] = odds[...,z+shift]
        if not np.isfinite(aligned).all():
            raise ValueError('Non-finite teacher map')
        aligned.setflags(write=False)
        return aligned
    return lambda frame: (frame['us'],prior())


class Engine:
    def __init__(self,root,student=None,teacher=None,simulation=False,table=None):
        self.table = table
        self.mount = None
        self.used = {}
        self.root,self.student,self.simulation = root,student,simulation
        self.carve = carve
        if student and os.getenv('DRONE_NATIVE','1')=='1' and shutil.which('g++'):
            self.carve = compile_carve()
        self.project = getattr(self.carve,'project',columns)
        self.picture = (lambda grid:png(self.project(grid),GEOMETRY)) if hasattr(self.carve,'project') else picture
        self.pack = getattr(self.carve,'pack',None) if os.getenv('DRONE_CANVAS','1')=='1' else None
        self.ground = GravityAlignedGroundProjector()
        self.memory = np.zeros(SHAPE,'f')
        self.rolling = None
        if os.getenv('DRONE_V4_ROLL')=='1':
            from .grid_v4 import RollingGrid
            self.rolling = RollingGrid()
        self.air_buffer = np.empty(SHAPE,'f') if hasattr(self.carve,'integrate') else None
        self.vehicle_cache = None
        self.teacher = AsyncTeacher(teacher) if teacher else None
        self.last = None
        self.safety = Safety()
        self.worker = ThreadPoolExecutor(1)
        self.job = None
        self.audit = None
        self.n = 0
        self.last_guard = None
        self.jsd_lookup = None
        self.matcher = None
        if os.getenv('DRONE_V4_FLOW')=='1' and student:
            from tools.urban_lab.flow_v4 import Matcher
            self.matcher = Matcher()
        self.stream_id = uuid.uuid4().hex
        self.inference = ThreadPoolExecutor(1)

    def predict_timed(self,*args):
        start = perf_counter()
        result = self.student.predict(*args)
        return result,1000*(perf_counter()-start)

    def vehicle_rays(self,points,g):
        # Reuse only exact fixed-rig observations. A new timestamp is
        # still handled independently by the freshness/decay rules.
        if self.vehicle_cache is not None:
            prev,ground,grid = self.vehicle_cache
            if g==ground and np.array_equal(prev,points):
                return grid
        grid = self.carve(points-np.array([0.,0.,g]),[0,0,1.5-g])
        grid.setflags(write=False)
        self.vehicle_cache = points.copy(),g,grid
        return grid

    def process(self,frame):
        start = perf_counter()
        if self.rolling:
            frame = self.rolling.local(frame)
            self.memory = self.rolling.view()
        t = frame['us']
        lidar = frame.get('lidar',np.empty((0,4))).copy()
        radar = frame.get('radar',np.empty((0,6))).copy()
        # A packet can remain available for inference for 150 ms. Count it
        # only once as an independent observation in temporal log odds.
        fresh = set()
        for k,age_us in frame['ages'].items():
            if t-age_us>self.used.get(k,-1):
                fresh.add(k)
                self.used[k] = t-age_us
        ground = self.ground.update(lidar if 'lidar' in fresh else np.empty((0,3)))
        g = 0. if ground is None else float(ground)
        lidar[:,2] -= g
        radar[:,2] -= g
        offset = np.array([0.,0.,g])
        origin = frame['origin']-offset
        camera = frame.get('camera')
        images,projections = [],[]
        drift = None
        if camera:
            image,K,T = camera
            from scipy.spatial.transform import Rotation
            mount = frame['rotation'].inv()*Rotation.from_matrix(T[:3,:3])
            if not frame['ages']['camera'] and not frame['ages']['pose']:
                if self.mount is None:
                    self.mount = mount
                else:
                    drift = np.degrees((self.mount.inv()*mount).magnitude())
            T = T.copy()
            T[:3,3] -= offset
            camera = image,K,T
            images = [image]
            projections = [K@np.linalg.inv(T)[:3]]
        if self.student:
            if getattr(getattr(self.student,'lift',None),'residual',None) is not None:
                if self.rolling or self.last is None or t-self.last>750000:
                    with torch.inference_mode():
                        self.student.lift.hidden.zero_()
            prediction = self.inference.submit(self.predict_timed,lidar,radar,camera,
                                               self.table if self.n%10==0 else None,origin[2])
        if 'lidar' in fresh:
            origins = frame.get('lidar_origins',origin+offset)-offset
            if self.air_buffer is not None:
                air = self.carve(lidar,origins,out=self.air_buffer)
            else:
                air = self.carve(lidar,origins)
        else:
            air = np.zeros(SHAPE,'f')
        if len(radar) and 'radar' in fresh:
            # Sparse Doppler returns do not establish free space.
            hits = np.floor(radar[:,:3].astype('f')*2+[100,100,3]).astype(int)
            valid = ((hits>=0)&(hits<SHAPE)).all(1)
            air[tuple(hits[valid].T)] += .5
        car = self.vehicle_rays(frame.get('car',np.empty((0,3))),g)
        seed_ms = (perf_counter()-start)*1000
        pose = frame['rotation'].as_euler('xyz',degrees=True).tolist()
        planes = []
        def image_map(indices,header):
            if self.pack:
                planes.append(packed_map(self.pack,indices,header))
            return png(indices,header)
        air_sign = self.project(air) if self.pack else None
        record = dict(schema='drone_v3',analysis_only_no_vehicle_control=True,downstream_allowed=False,
                      simulated=self.simulation,sequence=frame['sequence'],us=t,angles=pose,xyz=origin.tolist(),
                      ground_m=ground,ages=frame['ages'],seed_ms=seed_ms,tier=0,
                      lidar=len(lidar),radar=len(radar),
                      seed=image_map(air_sign,GEOMETRY) if self.pack else self.picture(air),
                      missing=sorted({'camera','lidar','radar'}-frame['ages'].keys()))
        save(self.root,'seed.json',record)
        scores = health(images,lidar,radar,projections,rgb=True,point_health=getattr(self.carve,'point_health',None))
        record['health'] = [float(s.mean()) for s in scores]
        quality = .2+.8*np.maximum(scores[1],scores[2])
        age = (t-self.last)/1e6 if self.last is not None else 0
        self.last = t
        if hasattr(self.carve,'integrate'):
            gain,coverage = self.carve.integrate(self.memory,car,air,quality,np.exp(-age),'car' in fresh)
        else:
            fused,gain,coverage = air_ground(car,air,quality)
            if 'car' not in fresh:
                fused -= car
            self.memory *= np.exp(-age)
            self.memory += fused
            np.clip(self.memory,-6,6,out=self.memory)
        prior = self.teacher.update(frame,defer_scale=hasattr(self.carve,'prior_map')) if self.teacher else None
        if self.rolling:
            self.rolling.commit(self.memory)
            record['grid_center_m'] = (self.rolling.center*.5).tolist()
            record['xyz'][:2] = (origin[:2]+self.rolling.center*.5).tolist()
            if prior is not None:
                data,scale = prior if isinstance(prior,tuple) else (prior,1.)
                aligned = np.roll(data,-self.rolling.center,axis=(0,1))
                for axis,d in enumerate(self.rolling.center):
                    if d:
                        aligned.swapaxes(0,axis)[slice(-d,None) if d>0 else slice(None,-d)] = 0
                prior = (aligned,scale) if isinstance(prior,tuple) else aligned
        if isinstance(prior,tuple):
            fused = image_map(self.carve.prior_map(self.memory,*prior),GEOMETRY)
        else:
            grid = self.memory if prior is None else self.memory+.3*prior
            fused = image_map(self.project(grid),GEOMETRY) if self.pack else self.picture(grid)
        record.update(teacher=prior is not None,coverage_pct=coverage if 'car' in frame else None,
                      fused=fused,
                      gain=image_map(self.project(gain.view('uint8')),GAIN))
        if self.student:
            (raw,labels,future,flows),duration = prediction.result()
            if os.getenv('DRONE_V4_GUARD')=='1':
                from tools.urban_lab.risk_v4 import temporal_guard,jsd_binary
                if hasattr(self.carve,'guard_map'):
                    semantic_plane,obs = self.carve.guard_map(labels)
                else:
                    semantic_plane = self.project(labels)
                    flags = cv2.inRange(labels.reshape(-1,16),1,10)
                    obs = self.project(flags.reshape(SHAPE))>0
                sign = air_sign if self.pack else np.where(columns(air)>0,2,columns(air,cv2.REDUCE_MIN)<0)
                free = sign==1
                visible = sign!=0
                center = record.get('grid_center_m',[0,0])
                record['flicker'] = None
                if self.last_guard is not None:
                    old,clear,seen,xy,stamp = self.last_guard
                    delta = tuple(np.rint((np.asarray(xy)-center)*2).astype(int))
                    if 0<t-stamp<=200000 and max(map(abs,delta))<4:
                        shift = lambda a:np.roll(a,delta,axis=(0,1)) if any(delta) else a
                        record['flicker'] = temporal_guard(shift(old),obs,(shift(clear),free),visible&shift(seen))
                self.last_guard = obs,free,visible,center,t
                occupied = (semantic_plane>0).astype('uint8')
                if isinstance(prior,tuple):
                    record['tier_jsd'] = float(jsd_binary(np.array([.5,.39,.78])[sign],occupied,
                        1/(1+np.exp(-prior[0].max(-1)*prior[1]))).mean())
                else:
                    if self.jsd_lookup is None:
                        self.jsd_lookup = jsd_binary(np.repeat([.5,.39,.78],2),np.tile([0.,1.],3))
                    record['tier_jsd'] = float(self.jsd_lookup[2*sign+occupied].mean())
            else:
                semantic_plane = self.project(labels)
            if self.matcher:
                world = np.eye(4)
                world[:2,3] = record.get('grid_center_m',[0,0])
                raster = self.student.raster
                speed,gaussians = self.matcher.update(labels,radar_velocity(raster,True,True,weighted=True),world,t/1e6)
                if self.student.residual is not None:
                    speed += self.student.residual
                if self.student.forecast:
                    future,flows = self.student.forecast(labels,raster,speed)
                else:
                    future,flows = rollout(labels,raster,speed=speed,propagate=True,diagonal=True)
                witness = radar_velocity(raster,True,True,weighted=True,kernel=cv2.getGaussianKernel(7,1.55,cv2.CV_32F))
                record['narrow_witness_cells'] = int((np.linalg.norm(witness,axis=-1)>.8).sum())
                record['gaussians'] = gaussians
            record.update(tier=2 if prior is not None else 1,student=self.student.sha,mirror=self.student.mirror,
                          inference_ms=duration,raw_sha256=hashlib.sha256(np.ascontiguousarray(raw)).hexdigest(),
                          classes=cv2.calcHist([labels.reshape(-1,1)],[0],None,[17],[0,17]).astype(int).ravel().tolist(),
                          semantic=image_map(semantic_plane,SEMANTIC))
            if self.pack:
                record['planes'] = [planes[0],planes[3],planes[1],planes[2]]
            record['forecast'] = [png(self.project(a),SEMANTIC) for a in future]
            if self.job and self.job.done():
                self.audit = self.job.result()
                self.job = None
            if self.n%10==0 and self.job is None:
                # The audit owns its air map until it completes. Rotate the
                # scratch buffer instead of mutating a map still in use.
                if air is self.air_buffer:
                    self.air_buffer = np.empty_like(air)
                self.job = self.worker.submit(self.check,record.copy(),future,flows,lidar,air,car,gain,
                                              radar,frame.get('boxes',[]),drift,self.student.uq)
            if self.audit is not None:
                record['audit'] = self.audit
        record['processing_ms'] = 1000*(perf_counter()-start)
        record.update(stream_id=self.stream_id,publish_index=self.n)
        self.n += 1
        save(self.root,'live.json',record)
        return record

    def check(self,record,future,flows,lidar,air,car,gain,radar,boxes,drift,uq):
        result,_,_ = self.safety.check(future,None,None,boxes,record['us']/1e6,
                                                   lidar[:,:3],air,car,gain,drift=drift,radar=radar,
                                                   uq=uq['set_size'] if uq else None,sparse=flows)
        if uq:
            result['uq'] = {k:float(v.mean()) if v is not None else None for k,v in uq.items()}
        result['us'] = record['us']
        if 'car' not in record['ages']:
            result['blind_exposure_reduction_pct'] = None
        return result

    def close(self):
        self.inference.shutdown(wait=True)
        self.worker.shutdown(wait=True)
        if self.job:
            self.job.result()
        if self.teacher:
            self.teacher.pool.shutdown(wait=True,cancel_futures=True)
