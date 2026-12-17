"""Build a separate, bounded train-only cache from an existing trainval blob."""
import argparse
import io
import json
from pathlib import Path
import zipfile

import cv2
import numpy as np

from .stream_features import frames, rasterize, sensors
from .trainval import extract, index


def check_extra(rows, mini, metadata=Path('data/trainval-eval/v1.0-trainval')):
    from nuscenes.utils.splits import train
    excluded = {r['scene'] for group in mini.values() for r in group}
    scenes = {s['token']:s['name'] for s in json.loads((metadata/'scene.json').read_bytes())
              if s['name'] in set(train)-excluded}
    lookup = {r['token']:scenes[r['scene_token']] for r in json.loads((metadata/'sample.json').read_bytes())
              if r['scene_token'] in scenes}
    if (not rows or len(rows)>240 or len({r['token'] for r in rows}) != len(rows)
            or any(r['token'] not in lookup or lookup[r['token']] != r['scene'] for r in rows)):
        raise ValueError('Unverified or overlapping trainval training samples')


def prepare(root, blob):
    source = Path('data/trainval-eval')
    archive_path = source/blob
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)
    root.mkdir(exist_ok=True,parents=True)
    cache = root/'features'
    cache.mkdir(exist_ok=True)
    if (cache/'training.json').exists():
        raise FileExistsError('Use a new training cache')
    if not (root/'index.json').exists():
        index(root,5,train_source=source)
    info = json.loads((root/'index.json').read_bytes())
    if info.get('split')!='train':
        raise ValueError('Expected a separate train index')
    with archive_path.open('rb') as stream:
        extract(root,False,stream)
    tables = json.loads((root/'tables.json').read_bytes())
    candidates = []
    cv2.setNumThreads(1)
    with zipfile.ZipFile('data/downloads/surroundocc/train.zip') as z:
        labels = {Path(p).name:p for p in z.namelist() if p.endswith('.npy')}
        for token,row in info['selected'].items():
            packet = row['packet']
            name = Path(packet['LIDAR_TOP']).name+'.npy'
            if name not in labels or not all((root/p).is_file() for p in packet.values()):
                continue
            sparse = np.load(io.BytesIO(z.read(labels[name])),allow_pickle=False)
            y,_ = sensors.occupancy.sparse_to_dense(sparse)
            support = [int(np.count_nonzero(y==i)) for i in (2,6,7)]
            candidates.append((token,row,support))
        # Keep up to 160 positives and reserve the rest for diverse backgrounds.
        rng = np.random.default_rng(42)
        rng.shuffle(candidates)
        rare = [v for v in candidates if sum(v[2][:2])][:160]
        seen = {v[0] for v in rare}
        selected = (rare+[v for v in candidates if v[0] not in seen])[:240]
        rows = [dict(token=t,scene=r['scene'],frame=r['frame']) for t,r,_ in selected]
        check_extra(rows,frames())
        counts = np.array([v[2] for v in selected])
        print('Frames, bicycle/motorcycle/pedestrian support',len(rows),(counts>0).sum(0),counts.sum(0))
        for token,row,_ in selected:
            packet = {k:(root/p).read_bytes() for k,p in row['packet'].items()}
            x,_ = rasterize(tables,token,packet)
            name = Path(row['packet']['LIDAR_TOP']).name+'.npy'
            y,_ = sensors.occupancy.sparse_to_dense(np.load(io.BytesIO(z.read(labels[name])),allow_pickle=False))
            np.savez(cache/(token+'.npz'),x=x.astype('float16'),y=y)
    (cache/'history.json').write_text('2')
    (cache/'training.json').write_text(json.dumps(rows))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('work/lab-next5/train'))
    parser.add_argument('--part',type=int,choices=range(1,11),default=1)
    args = parser.parse_args()
    prepare(args.root,f'v1.0-trainval{args.part:02d}_blobs.tgz')
