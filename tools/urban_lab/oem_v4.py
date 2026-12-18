"""Build an offline engineering report. Never transmit frames or promote model claims."""
import json
from pathlib import Path


def pareto(rows):
    def vector(r):
        return [-r['miou'],r['latency'],r['vram'],r['drop'],r['sensors']]
    for row in rows:
        x = vector(row)
        row['pareto'] = not any(all(a<=b for a,b in zip(vector(other),x)) and vector(other)!=x for other in rows)
    return rows


def build(root):
    def read(name):
        return json.loads((root/name).read_bytes())
    weather = read('drone-independent23/robustness_report.json')['results']
    metrics = read('v4/health.json')['scenarios']
    flow = read('v4/flow.json')
    crc = read('v4/crc.json')
    matrix = []
    for key in ('CR','CL','CLR'):
        rows = [r for r in weather if r['config']==key]
        clean = next(r for r in rows if r['scenario']=='clean')
        matrix.append(dict(config=key,sensors=len(key),iou=clean['iou_pct'],miou=clean['miou_pct'],
                           drop=round(clean['miou_pct']-min(r['miou_pct'] for r in rows),3),
                           latency=clean['median_latency_ms'],vram=clean['peak_vram_mb'],
                           map=None,ade=None,fde=None))
    cases = []
    for name,row in metrics.items():
        experts = row['experts']
        cases.append(dict(lab='weather',case=name,delta_lidar=experts['CLR']-experts['CR'],
                          delta_radar=experts['CLR']-experts['CL'],jsd=row['jsd'],delta_risk=None))
    for key in ('control','dual','v4'):
        r = flow[key]
        counts = r['alerts']['shifted']['priority']
        cases.append(dict(lab='urban',case=key,fn=counts['fn'],fp=counts['fp'],
                          ade=r['flow']['ADE_m'],fde=r['flow']['FDE_m']))
    failures = [r for r in flow['v4']['alerts']['shifted']['events'] if r['priority_event'] in ('fp','fn')]
    failures.sort(key=lambda r:(r['priority_event']!='fn',r['horizon'],abs(r['offset'])))
    output = dict(matrix=pareto(matrix),cases=cases,crc=crc['horizons'],state='pending_engineer_review',
                  urban_failures=failures,highest_conflict=max(metrics,key=lambda k:metrics[k]['jsd']),
                  analysis_only_no_vehicle_control=True,downstream_allowed=False)
    (root/'v4/oem.json').write_text(json.dumps(output,allow_nan=False,indent=2))


if __name__=='__main__':
    build(Path('work'))
