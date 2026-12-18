"""Recheck frame identity, per-minute deadlines and cadence from raw browser samples."""
import argparse
import json
import math
from pathlib import Path


def summarize(data,mode,timeline=None,render=None):
    n = data['count']
    sender = data.get('sender')
    if (mode in ('udp','ws') and (not sender or sender['protocol']!=mode or sender['ticks']!=n)
            or mode=='replay' and sender):
        raise ValueError('Transport does not match timing evidence')
    worker = data['summary']
    origin = (sender['send_monotonic_ms'] if sender else worker['monotonic_ms'])-data['clock']['offset']
    if abs(origin-data['origin'])>1e-5 or not math.isfinite(origin):
        raise ValueError('Inconsistent clock origin')
    drift = abs(data['endClock']['offset']-data['clock']['offset'])
    margin = drift+data['clock']['error']
    rows = data['rows']
    ordered = True
    samples = {}
    duplicates = []
    for i,received,paint,maps in rows:
        if not isinstance(i,int) or not 0<=i<n or not origin+100*i<=received<=paint or not math.isfinite(paint) or maps<3:
            raise ValueError('Invalid presentation record')
        if samples and (i<=prev or paint<=last):
            ordered = False
        if i in samples:
            duplicates.append(i)
            continue
        samples[i] = (paint-origin-100*i,received-origin-100*i,paint-received)
        prev,last = i,paint
    if len(samples)<2:
        raise ValueError('Insufficient evidence')
    span = last-rows[0][2]
    fps = 1000*(len(samples)-1)/span if span>0 else 0.
    def window(start,end):
        ids = [i for i in range(start,end) if i in samples]
        delays = sorted(samples[i][0] for i in ids)
        return dict(first=start,last=end-1,shown=len(ids),missing=end-start-len(ids),
                    late=sum(x>=100 for x in delays),uncertain=sum(x<100<=x+margin for x in delays),
                    p95=delays[math.ceil(.95*len(ids))-1] if ids else None,
                    maximum=max(delays,default=None))
    total = window(0,n)
    minutes = [window(i,n if n-i<=601 else i+600) for i in range(0,n-1,600)]
    # The final endpoint is part of the last minute.
    strict = bool(data['realtime'] and ordered and len(samples)==n and all(row[3]==4 for row in rows)
                  and total['maximum']+margin<100
                  and abs(fps-10)<.1 and drift<data['clock']['error']+data['endClock']['error']+1
                  and worker['frames']==worker['input_ticks']==n and worker['device']=='cuda')
    worst = sorted(samples,key=lambda i:samples[i][0],reverse=True)[:20]
    stages = {}
    timing = {}
    if timeline:
        # Monotonic sender/worker timestamps are on the same WSL host.
        start = origin+data['clock']['offset']
        for i,begin,end,process,inference in timeline:
            if i in stages or not 0<=i<n or end<begin:
                raise ValueError('Invalid worker timeline')
            release = start+i*100
            stages[i] = dict(start_ms=begin-release,worker_ms=end-release,
                             process_ms=process,inference_ms=inference)
            if i in samples:
                stages[i]['to_dom_ms'] = samples[i][1]-(end-release)
        if len(stages)!=worker['frames']:
            raise ValueError('Incomplete worker timing')
    if render is not None:
        strict = strict and [row[0] for row in render]==list(range(n))
        for i,begin,end in render:
            if not (0<=i<n and math.isfinite(begin) and begin<=end and math.isfinite(end)):
                raise ValueError('Invalid React trace')
            row = stages.setdefault(i,{})
            row.setdefault('commit_ms',end-begin)
            if 'worker_ms' in row:
                row.setdefault('to_react_ms',begin-origin-100*i-row['worker_ms'])
    for name in ('start_ms','worker_ms','process_ms','inference_ms','to_dom_ms','to_react_ms','commit_ms'):
        values = sorted(row[name] for row in stages.values() if name in row)
        if values:
            timing[name] = dict(p95=values[math.ceil(.95*len(values))-1],
                                maximum=values[-1],late=sum(x>=100 for x in values))
    def phase(i):
        if stages.get(i,{}).get('worker_ms',0)>=100:
            return 'worker'
        return 'dom' if samples[i][1]>=100 else 'presentation'
    late_ids = [i for i,x in samples.items() if x[0]>=100]
    return dict(mode=mode,seconds=(n-1)/10,strict=strict,passed_30min=strict and n>=18001,
                duplicates=duplicates,missing_ids=[i for i in range(n) if i not in samples],
                late_ids=late_ids,timing=timing,
                deadline_crossed={k:sum(phase(i)==k for i in late_ids) for k in ('worker','dom','presentation')},
                p99=sorted(x[0] for x in samples.values())[math.ceil(.99*len(samples))-1],
                fps=fps,margin_ms=margin,minutes=minutes,
                worst=[dict(id=i,total_ms=samples[i][0],received_ms=samples[i][1],render_ms=samples[i][2],
                            **stages.get(i,{}))
                       for i in worst],**total)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('path',type=Path)
    root = parser.parse_args().path
    result = {}
    for mode in (('udp','ws') if (root/'udp.json').exists() else ('replay','ws')):
        timeline = root/(mode+'-timeline.json')
        render = root/(mode+'-render.json')
        result[mode] = summarize(json.loads((root/(mode+'.json')).read_text()),mode,
                                 json.loads(timeline.read_text()) if timeline.exists() else None,
                                 json.loads(render.read_text()) if render.exists() else None)
        print(mode,{k:v for k,v in result[mode].items() if not isinstance(v,list)})
    (root/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    if not all(row['strict'] for row in result.values()):
        raise SystemExit(1)
