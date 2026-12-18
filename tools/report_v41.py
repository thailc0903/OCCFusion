"""Pair offline events and independent browser sessions. Fail closed on missing evidence."""
import argparse
from collections import Counter
import json
from pathlib import Path
from .drone_soak_report import summarize


def read(path):
    return json.loads(path.read_bytes())


def transitions(before,after):
    def indexed(rows):
        data = {(row['token'],row['horizon'],row['offset']):row['priority_event'] for row in rows}
        if len(data)!=len(rows):
            raise ValueError('Duplicate event')
        return data
    a,b = indexed(before),indexed(after)
    if a.keys()!=b.keys() or not a:
        raise ValueError('Different event populations')
    actual = {'tp':1,'fn':1,'fp':0,'tn':0,None:None}
    if any(actual[a[k]]!=actual[b[k]] for k in a):
        raise ValueError('Ground truth mismatch')
    return dict(Counter(f'{a[k]}->{b[k]}' for k in a))


def benchmark(root,mode,meta):
    data = read(root/(mode+'.json'))
    worker = data['summary']
    if (worker['convgru']!={'sha256':meta['sha256'],'relative_gain':1} or
            worker.get('student',meta['student'])!=meta['student'] or
            read(root/'training.json')['student']!=meta['student'] or worker['downstream_allowed']):
        raise ValueError('Unexpected worker checkpoint or permissions')
    stats = summarize(data,mode,read(root/(mode+'-timeline.json')),read(root/(mode+'-render.json')))
    stats.update(source=str(root),sender=data['sender'],convgru=worker['convgru'],
                 graph_priority=worker.get('graph_priority',0),
                 student_from_worker=worker.get('student'),fec_lanes=worker.get('fec_lanes'),
                 worker_counters=worker['counters'],sensor_missing=worker['missing'],sensor_stale=worker['stale'],
                 fast_png_requested=worker.get('fast_png_requested',False),
                 student_from_manifest=meta['student'])
    if worker['counters'] or worker['missing'] or worker['stale']:
        stats['strict'] = stats['passed_30min'] = False
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('before',type=Path)
    parser.add_argument('udp',type=Path)
    parser.add_argument('ws',type=Path)
    parser.add_argument('--output',type=Path,default=Path('work/v41/comparison.json'))
    args = parser.parse_args()
    root = Path('work/v41')
    meta = read(root/'training.json')
    old = read(Path('work/v4/flow.json'))['v4']
    new = read(root/'metrics.json')['gru']
    if old['tokens']!=new['tokens']:
        raise ValueError('Different anchor windows')
    paired = {k:transitions(old['alerts'][k]['events'],new['priority_v41'][k]['events'])
              for k in ('original','shifted')}
    print(paired)
    report = dict(priority=paired,analysis_only_no_vehicle_control=True,downstream_allowed=False)
    for phase,paths in [('before',[args.before]*2),('after',[args.udp,args.ws])]:
        report[phase] = {}
        for mode,path in zip(('udp','ws'),paths):
            stats = benchmark(path,mode,meta)
            print(phase,mode,{k:stats[k] for k in ('fps','late','missing','p95','p99','maximum',
                  'deadline_crossed','passed_30min')},'duplicates',len(stats['duplicates']))
            report[phase][mode] = stats
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False))
    if not all(s['passed_30min'] for s in report['after'].values()):
        raise SystemExit(1)


if __name__=='__main__':
    main()
