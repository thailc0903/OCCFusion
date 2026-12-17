"""Causal sensor raster with optional past LiDAR sweeps for the small CUDA model."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from tools import run_phase2_safety_uq as sensors

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/nuscenes'
GT = DATA / 'occ_samples/nuscenes_occ/samples'
RADAR = np.dtype('f4,f4,f4,i1,i2,f4,f4,f4,f4,f4,i1,i1,i1,i1,i1,i1,i1,i1')
AXIS = (np.arange(200, dtype='f') - 99.5) / 2
X, Y = np.meshgrid(AXIS, AXIS, indexing='ij')
GROUND = np.stack((X, Y, np.zeros_like(X), np.ones_like(X)), -1).reshape(-1,4)
CAMERAS = ('CAM_FRONT','CAM_FRONT_LEFT','CAM_FRONT_RIGHT','CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT')
RADARS = ('RADAR_FRONT','RADAR_FRONT_LEFT','RADAR_FRONT_RIGHT','RADAR_BACK_LEFT','RADAR_BACK_RIGHT')


def causal_sample(entry, records, cutoff, max_age_us=150000):
    while entry and entry['timestamp'] > cutoff:
        earlier = records.get(entry['prev'])
        if earlier and earlier['timestamp'] >= entry['timestamp']:
            raise ValueError('Invalid timestamp chain')
        entry = earlier
    return entry if entry and cutoff - entry['timestamp'] <= max_age_us else None


def radar_returns(data):
    header, sep, body = data.partition(b'DATA binary\n')
    if not sep or b'SIZE 4 4 4 1 2 4 4 4 4 4 1 1 1 1 1 1 1 1' not in header:
        raise ValueError('Invalid nuScenes radar format')
    # PCD writers can pad the file past the declared point count.
    count = int(header.split(b'\nPOINTS ')[1].splitlines()[0])
    if count < 0 or len(body) < count*RADAR.itemsize:
        raise ValueError('Truncated radar packet')
    r = np.frombuffer(body, RADAR, count=count)
    good = (r['f14'] == 0) & (r['f11'] == 3) & (r['f3'] >= 0) & (r['f3'] < 7)
    rows = np.column_stack([r['f'+str(i)][good] for i in (0,1,2,8,9)])
    return rows[np.isfinite(rows).all(axis=1)]


def lidar_features(points):
    if points.ndim != 2 or points.shape[1] < 4 or not np.isfinite(points).all():
        raise ValueError('Invalid LiDAR frame')
    raster = np.zeros((24,200,200), dtype='f')
    xyz = np.floor(points[:,:3]*2 + np.array([100,100,10],dtype='f')).astype('i')
    keep = ((xyz >= 0) & (xyz < [200,200,16])).all(axis=1)
    x,y,z = xyz[keep].T
    raster[z,x,y] = 1.
    np.maximum.at(raster[16], (x,y), points[keep,3]/255.)
    raster[17] = np.hypot(X,Y)/70.
    return raster


def frames():
    folder = DATA / 'v1.0-mini'
    samples = {s['token']:s for s in json.loads((folder/'sample.json').read_bytes())}
    groups = dict(train=[], validation=[])
    for s in sorted(json.loads((folder/'scene.json').read_bytes()), key=lambda r:r['name']):
        split = 'validation' if s['name'] in ('scene-0103','scene-0916') else 'train'
        token = s['first_sample_token']
        for idx in range(s['nbr_samples']):
            groups[split].append(dict(scene=s['name'], frame=idx, token=token))
            token = samples[token]['next']
    return groups


def earlier_lidar(lidar, records, count):
    """Only follow the sensor's backward chain inside a 150 ms window."""
    if count not in range(4):
        raise ValueError('Expected 0 to 3 preceding sweeps')
    current = lidar
    for i in range(count):
        if not current['prev']:
            break
        earlier = records[current['prev']]
        if earlier['timestamp'] >= current['timestamp']:
            raise ValueError('Noncausal LiDAR history')
        if lidar['timestamp']-earlier['timestamp'] > 150000:
            break
        yield f'LIDAR_PREV_{i}', earlier
        current = earlier


def read_packet(tables, token, history=0):
    """Acquire encoded bytes only. Do not decode, project, or look up any annotations."""
    channels = tables['_sd_by_sample'][token]
    lidar = channels['LIDAR_TOP']
    packet = {'LIDAR_TOP': (DATA / lidar['filename']).read_bytes()}
    for key, sd in earlier_lidar(lidar,tables['sample_data'],history):
        packet[key] = (DATA / sd['filename']).read_bytes()
    for name in (*RADARS,*CAMERAS):
        sd = causal_sample(channels.get(name), tables['sample_data'], lidar['timestamp'])
        if sd is not None:
            packet[name] = (DATA/sd['filename']).read_bytes()
    return packet


def rasterize(tables, token, packet=None):
    channels = tables['_sd_by_sample'][token]
    lidar = channels['LIDAR_TOP']
    ref = lidar['timestamp']
    def transform(sd):
        def pose(row):
            return sensors._se3(row['translation'], row['rotation'])
        return pose(tables['ego_pose'][sd['ego_pose_token']]) @ pose(tables['calibrated_sensor'][sd['calibrated_sensor_token']])
    world_to_ref = np.linalg.inv(transform(lidar))
    if packet is None:
        packet = read_packet(tables, token)
    points = np.frombuffer(packet['LIDAR_TOP'], '<f4').reshape(-1,5)
    ages = {}
    scans = [points]
    for key, sd in earlier_lidar(lidar, tables['sample_data'],sum(k.startswith('LIDAR_PREV_') for k in packet)):
        prev = np.frombuffer(packet[key],'<f4').reshape(-1,5).copy()
        pose = (world_to_ref @ transform(sd)).astype('f')
        prev[:,:3] = prev[:,:3] @ pose[:3,:3].T + pose[:3,3]
        scans.append(prev)
        ages[key] = ref-sd['timestamp']
    out = lidar_features(np.concatenate(scans) if len(scans)>1 else points)
    for name in (*RADARS,*CAMERAS):
        sd = causal_sample(channels.get(name), tables['sample_data'], ref)
        if sd is None:
            continue
        ages[name] = ref - sd['timestamp']
        to_ref = world_to_ref @ transform(sd)
        if name in RADARS:
            r = radar_returns(packet[name])
            xy = r[:,:3] @ to_ref[:2,:3].T + to_ref[:2,3]
            v = r[:,3:] @ to_ref[:2,:2].T
            inside = ((xy >= -50) & (xy < 50)).all(axis=1)
            x,y = ((xy[inside]+50)*2).astype(int).T
            out[18,x,y] = 1.
            out[19:21,x,y] = np.clip(v[inside].T/20., -1., 1.)
        else:
            # JPEG IDCT at 1/8 resolution, sample a calibrated horizontal plane.
            im = cv2.imdecode(np.frombuffer(packet[name],np.uint8), cv2.IMREAD_REDUCED_GRAYSCALE_8)
            if im is None:
                raise ValueError('Camera image could not be decoded')
            k = np.array(tables['calibrated_sensor'][sd['calibrated_sensor_token']]['camera_intrinsic'])
            uvw = GROUND @ (k @ np.linalg.inv(to_ref)[:3]).astype('f').T
            u,v,d = uvw.T
            valid = (d > 1) & (u >= 0) & (u < sd['width']*d) & (v >= 0) & (v < sd['height']*d)
            u = (u[valid]/d[valid]/8).astype(int).clip(0, im.shape[1]-1)
            v = (v[valid]/d[valid]/8).astype(int).clip(0, im.shape[0]-1)
            out[21].flat[valid] = im[v,u]/255.
            out[22].flat[valid] = 1.
    out[23].fill(sum(k in ages for k in RADARS)/len(RADARS))
    return out, ages


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--history', type=int, choices=range(4), default=0)
    args = parser.parse_args()
    folder = args.out
    folder.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    tables = sensors._load_nuscenes_sensor_tables(DATA)
    tasks = frames()['train']
    for i,item in enumerate(tasks):
        token = item['token']
        x, ages = rasterize(tables, token, read_packet(tables,token,args.history))
        y = sensors._load_anchor_gt(tables, token, GT)
        if y is None:
            raise ValueError('Missing train annotation '+token)
        np.savez(folder/(token+'.npz'), x=x.astype('float16'), y=y)
        if not i%20:
            print(i, item['scene'], len(ages), flush=True)
    (folder/'history.json').write_text(json.dumps(args.history))
    (folder/'training.json').write_text(json.dumps(tasks))
    print('Prepared', len(tasks))
