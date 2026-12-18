"""Synthetic flight around a single measured nuScenes scene. No future or GT input."""
import base64
import json
from pathlib import Path
import numpy as np
import cv2
from scipy.spatial.transform import Rotation
from tools.urban_lab.stream_features import DATA,read_packet,rasterize,sensors

SOURCE = Path('work_dirs/infer_mini_cuda_v2')


def scene(token=None,tables=None):
    token = token or json.loads((SOURCE/'metadata.json').read_bytes())['sample_token']
    tables = tables or sensors._load_nuscenes_sensor_tables(DATA)
    packet = read_packet(tables,token)
    raw = np.frombuffer(packet['LIDAR_TOP'],'<f4').reshape(-1,5)
    raw = raw[(np.abs(raw[:,:2])<48).all(1)&(raw[:,2]>-3)&(raw[:,2]<4),:4].copy()
    raw[:,3] /= 255
    features,_ = rasterize(tables,token,packet)
    x,y = np.where(features[18]>0)
    radar = np.column_stack(((x-99.5)*.5,(y-99.5)*.5,np.zeros(len(x)),20*features[19,x,y],
                             20*features[20,x,y],np.zeros(len(x))))
    # Colorize the measured 3D samples using the real camera extrinsics.
    channels = tables['_sd_by_sample'][token]
    def transform(sd):
        def matrix(row):
            return sensors._se3(row['translation'],row['rotation'])
        return matrix(tables['ego_pose'][sd['ego_pose_token']])@matrix(tables['calibrated_sensor'][sd['calibrated_sensor_token']])
    ref = transform(channels['LIDAR_TOP'])
    rgb = np.repeat((raw[:,3:4]*255).astype('uint8'),3,1)
    for name,b in packet.items():
        if not name.startswith('CAM'):
            continue
        sd = channels[name]
        while sd['timestamp']>channels['LIDAR_TOP']['timestamp'] and sd['prev']:
            sd = tables['sample_data'][sd['prev']]
        K = np.array(tables['calibrated_sensor'][sd['calibrated_sensor_token']]['camera_intrinsic'])
        p = K@(np.linalg.inv(transform(sd))@ref)[:3]
        u,v,d = (raw[:,:3]@p[:,:3].T+p[:,3]).T
        im = cv2.imdecode(np.frombuffer(b,np.uint8),1)
        valid = (d>0)&(u>=0)&(u<im.shape[1]*d)&(v>=0)&(v<im.shape[0]*d)
        rgb[valid] = im[(v[valid]/d[valid]).astype(int),(u[valid]/d[valid]).astype(int)]
    ground = np.percentile(raw[:,2],10)
    raw[:,2] -= ground
    radar[:,2] -= ground
    return token,raw,rgb,radar,float(ground)


def sequence(name):
    """Measured keyframes aligned to the first LiDAR, causal sample and hold."""
    tables = sensors._load_nuscenes_sensor_tables(DATA)
    root = DATA/'v1.0-mini'
    samples = {s['token']:s for s in json.loads((root/'sample.json').read_bytes())}
    matches = [s for s in json.loads((root/'scene.json').read_bytes()) if s['name']==name]
    if len(matches)!=1:
        raise ValueError('Unknown mini scene')
    token = matches[0]['first_sample_token']
    frames = []
    while token:
        sd = tables['_sd_by_sample'][token]['LIDAR_TOP']
        def transform(key):
            row = tables[key][sd[key+'_token']]
            return sensors._se3(row['translation'],row['rotation'])
        matrix = transform('ego_pose')@transform('calibrated_sensor')
        _,pts,rgb,radar,g = scene(token,tables)
        if not frames:
            ref = np.linalg.inv(matrix)
            ground = g
            origin = sd['timestamp']
        T = ref@matrix
        for cloud in (pts,radar):
            cloud[:,2] += g
            cloud[:,:3] = cloud[:,:3]@T[:3,:3].T+T[:3,3]
            cloud[:,2] -= ground
        radar[:,3:] = radar[:,3:]@T[:3,:3].T
        frames.append(((sd['timestamp']-origin)/1e6,(token,pts,rgb,radar,ground),T[:2,3].copy()))
        token = samples[token]['next']
    return frames


def flight(source,count,loss=.05,seed=12,hz=10):
    if count<2 or not 0<=loss<1 or not 0<hz<=60:
        raise ValueError('Invalid simulation settings')
    dynamic = isinstance(source,list)
    _,points,colors,radar,_ = source[0][1] if dynamic else source
    key = 0
    rng = np.random.default_rng(seed)
    cam = np.diag([1.,-1.,-1.,1.])
    intrinsic = [[115,0,160],[0,115,90],[0,0,1]]
    car = points[(points[:,0]>0)&(np.abs(points[:,1])<points[:,0]*1.5),:3][:900]
    for i in range(count):
        if dynamic:
            if i/hz>source[-1][0]+.5:
                raise ValueError('Flight exceeds measured scene duration')
            while key+1<len(source) and source[key+1][0]<=i/hz:
                key+=1
            _,points,colors,radar,_ = source[key][1]
            delta = points[:,:2]-source[key][2]
            car = points[(delta[:,0]>0)&(np.abs(delta[:,1])<delta[:,0]*1.5),:3][:900]
        phase = 2*np.pi*i/(count-1)
        xyz = np.array([4*np.sin(phase),3*np.cos(phase),25-15*np.cos(phase)])
        if dynamic:
            xyz[:2] += source[key][2]
        rotation = Rotation.from_euler('xyz',[12*np.sin(phase),9*np.cos(phase),25*np.sin(phase)],degrees=True)
        t = 1_000_000+round(i*1e6/hz)
        def emit(kind,**values):
            return json.dumps(dict(v=3,seq=i,us=t,kind=kind,**values),separators=(',',':'))+'\n'
        gyro = ((previous.inv()*rotation).as_rotvec()*hz if i else np.zeros(3))
        previous = rotation
        records = [emit('pose',xyz=xyz.tolist(),xyzw=rotation.as_quat().tolist(),gyro=gyro.tolist())]
        local = rotation.inv().apply(points[:,:3]-xyz)
        d = -local[:,2]
        uv = (local[:,:2]*[115,-115]/d.clip(.1)[:,None]+[160,90]).astype(int)
        ids = np.flatnonzero((d>0)&((uv>=0)&(uv<[320,180])).all(1))
        ids = ids[np.argsort(-d[ids])]
        image = np.zeros((180,320,3),np.uint8)
        image[uv[ids,1],uv[ids,0]] = colors[ids]
        image = cv2.dilate(image,np.ones((3,3),'uint8'))
        jpeg = cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,75])[1]
        records.append(emit('camera',jpeg=base64.b64encode(jpeg).decode(),K=intrinsic,body_from_camera=cam.tolist()))
        keep = rng.choice(ids,min(len(ids),900),replace=False)
        if len(keep):
            records.append(emit('lidar',points=np.column_stack((local[keep],points[keep,3],np.zeros(len(keep)))).round(4).tolist()))
        if len(radar):
            r = radar[:500]
            records.append(emit('radar',points=np.column_stack((rotation.inv().apply(r[:,:3]-xyz),
                         rotation.inv().apply(r[:,3:]),np.zeros(len(r)))).round(4).tolist()))
        records.append(emit('car',points=car.round(4).tolist()))
        yield [line for line in records if not i or rng.random()>=loss]
