"""Select official validation scenes outside mini and compare two CUDA checkpoints."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tarfile
import zipfile

import numpy as np


def extract(root, metadata, source):
    if metadata:
        wanted = {f'v1.0-trainval/{k}.json' for k in
                  ('scene','sample','sensor','calibrated_sensor','sample_data','ego_pose')}
    else:
        wanted = set(json.loads((root/'index.json').read_bytes())['files'])
    found = 0
    # Consume one archive at a time, keeping regular files on the allowlist only.
    with tarfile.open(fileobj=source,mode='r|gz',bufsize=1024*1024) as archive:
        for item in archive:
            name = item.name.removeprefix('./')
            if name not in wanted or not item.isfile():
                continue
            path = (root/name).resolve()
            if not path.is_relative_to(root.resolve()):
                raise ValueError('Unsafe archive name')
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp = path.with_name(path.name+'.partial')
            with archive.extractfile(item) as src, tmp.open('wb') as dst:
                shutil.copyfileobj(src,dst,1024*1024)
            if tmp.stat().st_size != item.size:
                raise ValueError(name)
            if path.exists():
                import filecmp
                if not filecmp.cmp(path,tmp,shallow=False):
                    raise ValueError(f'Existing file differs: {path}')
                tmp.unlink()
            else:
                tmp.replace(path)
            found += 1
    if metadata and found != len(wanted):
        raise ValueError('Incomplete metadata')
    print('Archive matches',found)


def index(root, stride, train_source=None):
    import ijson
    from nuscenes.utils.splits import val, train
    from .stream_features import frames, causal_sample, earlier_lidar, CAMERAS, RADARS

    def rows(name):
        with ((train_source or root)/'v1.0-trainval'/(name+'.json')).open('rb') as f:
            yield from ijson.items(f,'item',use_float=True)
    excluded = {r['scene'] for group in frames().values() for r in group}
    wanted = set(train if train_source else val)-excluded
    scenes = {s['token']:s for s in rows('scene') if s['name'] in wanted}
    if len(scenes) != len(wanted):
        raise ValueError('Incomplete trainval scene table')
    samples = {s['token']:s for s in rows('sample') if s['scene_token'] in scenes}
    selected = {}
    for scene in sorted(scenes.values(),key=lambda x:x['name']):
        token = scene['first_sample_token']
        for i in range(scene['nbr_samples']):
            if i % stride == 0:
                selected[token] = dict(scene=scene['name'],frame=i)
            token = samples[token]['next']
    channels = {r['token']:r['channel'] for r in rows('sensor')}
    cal = {r['token']:r for r in rows('calibrated_sensor')}
    keys = {t:{} for t in selected}
    records = {}
    for row in rows('sample_data'):
        token = row['sample_token']
        if token not in selected:
            continue
        if not row['is_key_frame'] and abs(row['timestamp']-samples[token]['timestamp'])>300000:
            continue
        records[row['token']] = row
        if row['is_key_frame']:
            keys[token][channels[cal[row['calibrated_sensor_token']]['sensor_token']]] = row
    required = set()
    files = set()
    for token,ref in keys.items():
        lidar = ref['LIDAR_TOP']
        packet = {'LIDAR_TOP':lidar}
        packet.update(earlier_lidar(lidar,records,2))
        for name in (*CAMERAS,*RADARS):
            sd = causal_sample(ref[name],records,lidar['timestamp'])
            if sd:
                packet[name] = sd
        for v in packet.values():
            filename = Path(v['filename'])
            if (not filename.parts or filename.parts[0] not in ('samples','sweeps')
                    or '..' in filename.parts or not (root/filename).resolve().is_relative_to(root.resolve())):
                raise ValueError('Unexpected sensor path')
        selected[token]['packet'] = {k:v['filename'] for k,v in packet.items()}
        files.update(selected[token]['packet'].values())
        required.update(sd['ego_pose_token'] for sd in packet.values())
    poses = {p['token']:p for p in rows('ego_pose') if p['token'] in required}
    if set(poses) != required:
        raise ValueError('Incomplete pose table')
    tables = dict(ego_pose=poses,calibrated_sensor=cal,sample_data=records,_sd_by_sample=keys)
    info = dict(split='train' if train_source else 'val',stride=stride,selected=selected,files=sorted(files),excluded=sorted(excluded))
    (root/'tables.json').write_text(json.dumps(tables))
    (root/'index.json').write_text(json.dumps(info))
    print('Selected scenes, frames, sensor files',len(scenes),len(selected),len(files))


def evaluate(root, before, after, gt, output, allow_partial, reference=None):
    import cv2
    import torch
    from .stream_model import StreamNet, StreamSession, calibrate_head, occ, check_training
    from .stream_features import frames, rasterize, sensors
    cv2.setNumThreads(1)
    info = json.loads((root/'index.json').read_bytes())
    tables = json.loads((root/'tables.json').read_bytes())
    groups = frames()
    mini = {r['scene'] for group in groups.values() for r in group}
    from nuscenes.utils.splits import val
    if (info.get('split','val')!='val' or set(info['excluded']) != mini
            or not {r['scene'] for r in info['selected'].values()} <= set(val)-mini):
        raise ValueError('Unexpected overlap with mini')
    available = {t:r for t,r in info['selected'].items()
                 if all((root/p).is_file() for p in r['packet'].values())}
    if reference:
        prior = json.loads(reference.read_bytes())
        tokens = prior['tokens']
        if (not tokens or len(set(tokens)) != len(tokens) or not set(tokens)<=available.keys()
                or prior['sha256']['after'] != hashlib.sha256(before.read_bytes()).hexdigest()):
            raise ValueError('Expected the same evaluation tokens and previous VRU checkpoint')
        available = {t:available[t] for t in tokens}
    print('Complete sensor packets',len(available),'/',len(info['selected']))
    if not available or (not allow_partial and len(available)!=len(info['selected'])):
        raise ValueError('Missing sensor packets. Use --partial only for a labelled subset.')
    sessions = {}
    hashes = {}
    for key,path in [('before',before),('after',after)]:
        state = torch.load(path,map_location='cpu',weights_only=True)
        check_training(state,groups)
        model = StreamNet(spatial=state.get('spatial',False),lidar_gate=state.get('lidar_gate',False))
        model.load_state_dict(state['state'])
        calibrate_head(model,.6,.35)
        sessions[key] = StreamSession(model,True,True)
        hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    matrices = {}
    with zipfile.ZipFile(gt) as archive:
        labels = {Path(p).name:p for p in archive.namelist() if p.endswith('.npy')}
        for i,(token,row) in enumerate(available.items()):
            packet = {k:(root/p).read_bytes() for k,p in row['packet'].items()}
            x,_ = rasterize(tables,token,packet)
            pred = {k:s.predict(x) for k,s in sessions.items()}
            name = Path(row['packet']['LIDAR_TOP']).name+'.npy'
            sparse = np.load(io.BytesIO(archive.read(labels[name])),allow_pickle=False)
            dense,_ = sensors.occupancy.sparse_to_dense(sparse)
            bucket = matrices.setdefault(row['scene'],{})
            for key,y in pred.items():
                bucket[key] = bucket.get(key,0)+occ.confusion_statistics(y,dense)
            if i%100==0:
                print(i, row['scene'],flush=True)
    report = dict(analysis_only=True,downstream_allowed=False,split='val excluding mini',sha256=hashes,
                  stride=info['stride'],expected=len(info['selected']),evaluated=len(available),
                  partial=len(available)!=len(info['selected']),tokens=list(available),
                  by_scene={s:{k:occ.summarize(v) for k,v in m.items()} for s,m in matrices.items()},
                  pooled={k:occ.summarize(sum(m[k] for m in matrices.values())) for k in sessions})
    if reference and report['pooled']['before'] != prior['pooled']['after']:
        raise ValueError('Previous VRU confusion matrix did not reproduce')
    output.parent.mkdir(exist_ok=True,parents=True)
    output.write_text(json.dumps(report,allow_nan=False,indent=2))
    for key,metrics in report['pooled'].items():
        print(key,metrics['semantic_miou'],{c['name']:c['iou'] for c in metrics['per_class_semantic'] if c['label'] in (2,6,7)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['meta','sensor','index','eval'])
    parser.add_argument('--root',type=Path,default=Path('data/trainval-eval'))
    parser.add_argument('--stride',type=int,default=5)
    parser.add_argument('--partial',action='store_true')
    parser.add_argument('--reference',type=Path)
    parser.add_argument('--gt',type=Path,default=Path('data/downloads/val.zip'))
    parser.add_argument('--before',type=Path,default=Path('work/lab-next2/rot.pt'))
    parser.add_argument('--after',type=Path,default=Path('work/lab-next4/vru.pt'))
    parser.add_argument('--out',type=Path,default=Path('work/lab-next4/trainval.json'))
    args = parser.parse_args()
    if args.stride<1:
        parser.error('Invalid stride')
    args.root.mkdir(parents=True,exist_ok=True)
    if args.action in ('meta','sensor'):
        extract(args.root,args.action=='meta',sys.stdin.buffer)
    elif args.action=='index':
        index(args.root,args.stride)
    else:
        evaluate(args.root,args.before,args.after,args.gt,args.out,args.partial,args.reference)
