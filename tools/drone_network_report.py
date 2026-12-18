"""Cross-check paired stress measurements from run_drone_soak.sh."""
import argparse
import json
from pathlib import Path

from .drone_soak_report import summarize


def inspect(root,mode):
    def read(suffix):
        return json.loads((root/(mode+suffix+'.json')).read_bytes())
    data = read('')
    timeline = read('-timeline')
    result = summarize(data,mode,timeline,read('-render'))
    worker,sender = data['summary'],data['sender']
    channel,load = sender['channel'],sender['load']
    elapsed = load['end_ms']-load['start_ms']
    if not (load['start_ms']<=sender['send_monotonic_ms'] and
            load['end_ms']>=max(t[2] for t in timeline) and elapsed>0):
        raise ValueError('CPU workload did not cover the worker timeline')
    cpu = 100000*load['cpu_s']/elapsed
    kinds = ('camera','pose','lidar','radar','car')
    lost = [channel['lost'].get(k,0) for k in kinds]
    repaired = [worker['recovered'].get(k,0) for k in kinds]
    if any(not 0<=r<=l for r,l in zip(repaired,lost)):
        raise ValueError('Invalid recovery counts')
    if not (40<=cpu<=60 and channel['loss']==.01 and all(
            channel['attempted'][k]==data['count'] for k in kinds)):
        raise ValueError('Wrong load, loss or sensor count')
    return dict(protocol=mode,protected=channel['fec'],compact=channel.get('compact',False),cpu_pct=cpu,
                batch=load.get('batch',False),nice=load.get('nice'),
                incomplete_maps=[r[0] for r in data['rows'] if r[3]!=4],
                passed_30min=result['passed_30min'],hz=result['fps'],
                sensor_losses=dict(zip(kinds,lost)),dropped=sum(lost),
                parity_losses=channel['lost'].get('xor',0),recovered=sum(repaired),
                unresolved=sum(lost)-sum(repaired),stale=worker['stale'],
                absent=worker['missing'],delay_ms=channel['delay_ms'],
                bytes=channel['sent_bytes'],shown=result['shown'],late=result['late'],
                missing=result['missing'],duplicates=len(result['duplicates']),
                margin=result['margin_ms'],p95=result['p95'],p99=result['p99'],
                maximum=result['maximum'],worst=result['worst'][0],
                timing=result['timing'],late_ids=result['late_ids'])


def compare(plain,protected):
    rows = [inspect(root,mode) for root in (plain,protected) for mode in ('udp','ws')]
    for i,row in enumerate(rows):
        if (row['protected']!=(i>=2) or any(row[k]!=rows[0][k] for k in
                ('sensor_losses','delay_ms'))):
            raise ValueError('Mismatched network conditions')
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('plain',type=Path)
    parser.add_argument('protected',type=Path)
    args = parser.parse_args()
    rows = compare(args.plain,args.protected)
    (args.protected/'network.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
    for row in rows:
        print({k:v for k,v in row.items() if k not in ('timing','worst','late_ids')})
    if not all(r['passed_30min'] for r in rows[2:]):
        raise SystemExit(1)
