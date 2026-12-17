"""Paired two-fold scene holdout on mini_train. Never initialize from full-split weights."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .stream_model import StreamNet, StreamSession, calibrate_head, frames, occ, train
from .stream_features import DATA, sensors, read_packet, rasterize


def folds(rows):
    scenes = sorted({r['scene'] for r in rows})
    if len(scenes) < 2 or len({r['token'] for r in rows}) != len(rows):
        raise ValueError('Expected unique tokens and independent scenes')
    for offset in range(2):
        yield scenes[offset::2]


def evaluate(folder, out, epochs):
    rows = frames()['train']
    out.mkdir(parents=True, exist_ok=True)
    result = dict(epochs=epochs, analysis_only=True, folds=[])
    pooled = {}
    for i, excluded in enumerate(folds(rows)):
        test = [r for r in rows if r['scene'] in excluded]
        fit = [r for r in rows if r['scene'] not in excluded]
        fold = dict(test=test, train_count=len(fit), models={})
        for name, focus, dice in [('uniform', False, 1.3), ('focus', True, 1.6)]:
            path = out / f'{i}-{name}.pt'
            if not path.exists():
                train(folder, path, epochs, dice_weight=dice, transpose=True,
                      focus=focus, exclude=excluded)
            state = torch.load(path, map_location='cpu', weights_only=True)
            if (state['train'] != fit or state['init_sha256'] or state['teacher_sha256']
                    or len(state['loss']) != epochs or state['focus'] != focus
                    or state['dice_weight'] != dice or not state['transpose']):
                raise ValueError('Incompatible fold checkpoint')
            model = StreamNet(spatial=state.get('spatial',False),lidar_gate=state.get('lidar_gate',False))
            model.load_state_dict(state['state'])
            calibrate_head(model, .6, .35)
            session = StreamSession(model, True)
            counts = {}
            for row in test:
                with np.load(folder / (row['token']+'.npz'), allow_pickle=False) as data:
                    pred = session.predict(data['x'])
                    matrix = occ.confusion_statistics(pred, data['y'])
                counts.setdefault(row['scene'], np.zeros_like(matrix))[:] += matrix
            del session, model
            torch.cuda.empty_cache()
            combined = sum(counts.values())
            pooled[name] = pooled.get(name, 0) + combined
            fold['models'][name] = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                metrics=occ.summarize(combined), by_scene={k:occ.summarize(v) for k,v in counts.items()})
            print(i, name, fold['models'][name]['metrics']['semantic_miou'], flush=True)
        result['folds'].append(fold)
    result['pooled'] = {k:occ.summarize(v) for k,v in pooled.items()}
    (out/'scores.json').write_text(json.dumps(result, allow_nan=False, indent=2))


def replay_holdouts(folder, out):
    """Re-evaluate identical from-scratch weights with extra past LiDAR and mirror TTA."""
    import cv2
    cv2.setNumThreads(1)
    tables = sensors._load_nuscenes_sensor_tables(DATA)
    rows = frames()['train']
    scores = json.loads((out/'scores.json').read_bytes())
    pooled = {}
    result = {}
    for i,excluded in enumerate(folds(rows)):
        path = out / f'{i}-uniform.pt'
        state = torch.load(path,map_location='cpu',weights_only=True)
        reference = scores['folds'][i]
        test = [r for r in rows if r['scene'] in excluded]
        if (state['train'] != [r for r in rows if r['scene'] not in excluded]
                or test != reference['test'] or state['init_sha256'] or state['teacher_sha256']
                or hashlib.sha256(path.read_bytes()).hexdigest() != reference['models']['uniform']['sha256']):
            raise ValueError('Holdout mismatch')
        sessions = {}
        for name in ('single','history','mirror_history'):
            model = StreamNet(spatial=state.get('spatial',False),lidar_gate=state.get('lidar_gate',False))
            model.load_state_dict(state['state'])
            calibrate_head(model,.6,.35)
            sessions[name] = StreamSession(model,True,name=='mirror_history')
        counts = {}
        for row in test:
            token = row['token']
            packet = read_packet(tables,token,2)
            multi,_ = rasterize(tables,token,packet)
            single,_ = rasterize(tables,token,{k:v for k,v in packet.items() if not k.startswith('LIDAR_PREV_')})
            predictions = {name:session.predict(single if name=='single' else multi)
                           for name,session in sessions.items()}
            with np.load(folder/(token+'.npz'),allow_pickle=False) as data:
                np.testing.assert_array_equal(single.astype(np.float16),data['x'])
                gt = data['y']
            scene = counts.setdefault(row['scene'],{})
            for name,pred in predictions.items():
                mat = occ.confusion_statistics(pred,gt)
                scene[name] = scene.get(name,0)+mat
                pooled[name] = pooled.get(name,0)+mat
        for scene,values in counts.items():
            result[scene] = {k:occ.summarize(v) for k,v in values.items()}
            print(scene, [v['semantic_miou'] for v in result[scene].values()],flush=True)
    metrics = dict(pooled={k:occ.summarize(v) for k,v in pooled.items()},by_scene=result)
    if metrics['pooled']['single'] != scores['pooled']['uniform']:
        raise ValueError('Baseline does not reproduce')
    (out/'replay.json').write_text(json.dumps(metrics,allow_nan=False,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--epochs', type=int, default=32)
    parser.add_argument('--replay',action='store_true')
    args = parser.parse_args()
    if args.replay:
        replay_holdouts(args.features,args.out)
    else:
        evaluate(args.features, args.out, args.epochs)
