"""Pair frozen and signal-only fusion on identical CUDA predictions."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np

from tools.benchmark_fusion_robustness import SCENARIO_HEALTH_WEIGHTS
from tools.corruption.adverse_weather import spatial_sensor_health_ensemble
from tools.evaluate_occupancy import confusion_statistics, summarize

CONFIGS = ('CR','CL','CLR')
PRIOR = np.array([.85,.95,1.0],np.float32)


def pool(logits,quality,*,mode='probability',prior=PRIOR):
    """Bound the influence of a sparse/missing quality signal. No scenario input."""
    if len(logits)!=3 or len(quality)!=3:
        raise ValueError('Expected CR, CL, CLR')
    shape = logits[0].shape
    if (len(shape)!=4 or shape[-1]!=17 or any(x.shape!=shape for x in logits)
            or any(q.shape!=shape[:2] or not np.isfinite(q).all() for q in quality)):
        raise ValueError('Invalid ensemble shape or signal')
    weights = np.stack(quality).astype('f').clip(0,1)
    weights = prior[:,None,None]*(.85+.30*weights)
    weights /= weights.sum(0)
    scores = np.zeros(shape,'f')
    for x,w in zip(logits,weights):
        for start in range(0,len(x),16):
            sl = slice(start,start+16)
            z = x[sl].astype('f')
            if not np.isfinite(z).all():
                raise ValueError('Invalid model logits')
            if mode=='probability':
                z -= z.max(-1,keepdims=True)
                np.exp(z,out=z)
                z /= z.sum(-1,keepdims=True)
            elif mode!='logits':
                raise ValueError('Expected probability or logits')
            scores[sl] += z*w[sl,...,None,None]
    return scores


def read_inputs(root,scenario,index,token):
    parts = []
    for name in CONFIGS:
        with np.load(root/f'{scenario}-{index}-{name}.npz') as arr:
            if str(arr['token'])!=token:
                raise ValueError('Sample token mismatch')
            parts.append(dict(arr))
    return parts


def compare(folder,indices,development=False):
    folder = Path(folder)
    report = json.loads((folder/'robustness_report.json').read_text())
    root = folder/'inputs'
    output = {}
    for scenario in report['scenarios']:
        stats = {}
        times = []
        for i in indices:
            token = report['evaluated_frames'][i]['sample_token']
            parts = read_inputs(root,scenario,i,token)
            truth = np.load(root/f'gt-{i}.npy')
            logits = [r['logits'] for r in parts]
            quality = [r['quality'] for r in parts]
            preds = {k:(a['labels'],a['probability']) for k,a in zip(CONFIGS,parts)}
            def add(name,pred):
                stats[name] = stats.get(name,0)+confusion_statistics(pred,truth)
            for key,(labels,prob) in preds.items():
                add(key,labels)
            add('frozen',spatial_sensor_health_ensemble(preds,health_weights=SCENARIO_HEALTH_WEIGHTS[scenario])[0])
            add('v3',spatial_sensor_health_ensemble(preds,health_weights=dict(zip(CONFIGS,quality)))[0])
            if development:
                for mode in ('probability','logits'):
                    scores = pool(logits,quality,mode=mode)
                    best = scores[...,1:].argmax(-1)+1
                    value = scores[...,1:].max(-1)
                    for offset in (-1.,-.5,0.,.5,1.,1.5,2.):
                        free = scores[...,0]
                        threshold = free*np.exp(-offset) if mode=='probability' else free-offset
                        add(f'{mode}_{offset}',np.where(value>threshold,best,0))
            else:
                start = perf_counter()
                pred = fuse(logits,quality)
                times.append((perf_counter()-start)*1000)
                add('v31',pred)
        results = {key:summarize(value) for key,value in stats.items()}
        print(scenario,{k:round(100*v['semantic_miou'],3) for k,v in results.items()},flush=True)
        output[scenario] = dict(results=results,fusion_ms=times)
    return output


def fuse(logits,quality):
    # The original CL gate grows with streak density. At saturation it is
    # no longer a reliability estimate. Trust the redundant expert instead.
    saturation = float(np.clip((np.mean(quality[1])-.90)/.10,0,1))
    # When aggregate support is strong, favor both LiDAR experts and
    # reduce the foreground expansion used to compensate sparse returns.
    support = float(np.clip((np.mean(quality[2])-.56)/.02,0,1))
    prior = np.array([1.25,.75,1.],dtype='f')
    prior += support*np.array([-.65,.25,.25],dtype='f')
    prior = (1-saturation)*prior+saturation*np.array([.15,.10,1],dtype='f')
    scores = pool(logits,quality,mode='logits',prior=prior)
    # Fixed margin calibration on development frames. Never read the
    # corruption name or evaluation labels inside the inference path.
    scores[...,0] -= 1.-.8*support
    scores[...,1:11] += 1.25
    return scores.argmax(-1).astype('uint8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('--development',action='store_true')
    args = parser.parse_args()
    splits = {'development':[0,1]}
    if not args.development:
        splits['additional'] = [2,3]
    result = {k:compare(args.folder,v,args.development) for k,v in splits.items()}
    if not args.development:
        pooled = {}
        for scenario,dev in result['development'].items():
            extra = result['additional'][scenario]
            merged = {key:summarize(np.array(value['confusion_matrix'])+
                                    extra['results'][key]['confusion_matrix'])
                      for key,value in dev['results'].items()}
            pooled[scenario] = dict(results=merged,fusion_ms=dev['fusion_ms']+extra['fusion_ms'])
        result['pooled'] = pooled
    name = 'sweep.json' if args.development else 'comparison.json'
    (args.folder/name).write_text(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    main()
