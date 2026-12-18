"""Audit fixed-token comparisons and independent GPU, alert and browser criteria."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def read_load(path):
    # A failed E2E may terminate the writer in the middle of the last line.
    raw = path.read_bytes()
    truncated = not raw.endswith(b'\n')
    if truncated:
        raw = raw.rpartition(b'\n')[0]
    data = np.loadtxt(raw.splitlines(),ndmin=2)
    if len(data)<2 or data.shape[1]!=3 or not np.isfinite(data).all():
        raise ValueError('Invalid CPU load evidence')
    return data,truncated


def pedestrian(metrics):
    row = metrics['per_class_semantic'][6]
    if row['name'] != 'pedestrian' or not row['gt_count']:
        raise ValueError('Missing pedestrian support')
    return row['intersection']/row['gt_count'], row['prediction_count']-row['intersection']


def no_extra_alerts(base, new):
    for group, n in [('original',78),('shifted',312)]:
        old, current = base[group], new[group]
        for result in (old,current):
            if len(result['events']) != n:
                raise ValueError('Incomplete alert set')
        for x,y in zip(old['events'],current['events']):
            if any(x[k]!=y[k] for k in ('token','horizon','offset','valid_voxels')):
                raise ValueError('Unpaired corridor events')
        for mode in ('raw','priority'):
            if any(current[mode][k]>old[mode][k] for k in ('fp','fn')):
                return False
    return True


def browser(folder,run,seconds=30):
    log = (folder/'loaded.log').read_text().splitlines()
    summary = read(Path(log[0])/'summary.json')['groups']['urban']
    path = Path(summary['directory'])
    measurement = json.loads(next(s[13:] for s in (path/'playwright.log').read_text().splitlines()
                                  if s.startswith('Live cadence ')))
    worker = [json.loads(s) for s in (path/'replay.log').read_text().splitlines() if s.startswith('{')]
    configs = [r for r in worker if 'predecode' in r]
    if len(configs)!=1 or configs[0]['checkpoint']!=run['sha256'] or configs[0]['local_radar']!=run['local_radar']:
        raise ValueError('Live checkpoint or radar mode differs from benchmark')
    if configs[0].get('weighted_radar',False)!=run.get('weighted_radar',False):
        raise ValueError('Live radar weighting mismatch')
    if configs[0].get('radar_sigma',1.55)!=run.get('radar_sigma',1.55):
        raise ValueError('Live radar scale mismatch')
    if configs[0].get('adaptive_radar',False)!=run.get('adaptive_radar',False):
        raise ValueError('Live adaptive radar mismatch')
    if any(configs[0].get(k,False)!=run.get(k,False) for k in ('spatial','motion_guard','propagate','lidar_gate','diagonal','extended','slow_fill')):
        raise ValueError('Live spatial head or radar motion guard mismatch')
    delay = np.asarray(measurement['delays'])
    seq = np.asarray(measurement['sequence'])
    intervals = np.diff(measurement['shown'])
    load,truncated = read_load(folder/'load.log')
    cpu = (load[-1,1]-load[0,1])/(load[-1,0]-load[0,0])
    complete = (len(delay)==len(measurement['sequence'])==seconds*10+1 and len(intervals)==seconds*10
                and np.all(np.diff(measurement['sequence'])==1) and np.all(intervals>0))
    minutes = []
    if seconds>=60 and len(delay)==len(seq)==len(intervals)+1:
        for start in range(0,len(intervals),600):
            stop = min(start+600,len(intervals))
            window = delay[start:stop+int(stop==len(intervals))]
            minutes.append(dict(minute=start//600+1,frames=len(window),
                                hz=float(1000/intervals[start:stop].mean()),
                                p95=float(np.percentile(window,95)),maximum=float(window.max()),
                                late=int((window>=100).sum()),
                                gaps=int((np.diff(seq[start:stop+1])!=1).sum())))
    passed = (not truncated and summary['passed'] and summary['restart'] and complete and delay.min()>=0
              and delay.max()<100 and abs(intervals.sum()-seconds*1000)<100 and intervals.max()<200
              and np.all(load[:,2]>0) and cpu>=.8 and any('missed' in row for row in worker)
              and all(not row.get('missed') for row in worker))
    return dict(hz=float(1000/intervals.mean()),frames=len(delay),cpu_cores=float(cpu),
                minutes=minutes,elapsed_s=float(intervals.sum()/1000),
                certain_late=int((delay-measurement.get('uncertainty',0)>=100).sum()),
                missing=int(np.maximum(np.diff(seq)-1,0).sum()),
                late_sequences=seq[delay>=100].tolist(),p99=float(np.percentile(delay,99)),
                worker_missed=sum(r.get('missed',0) for r in worker),
                worker_max=max((r['slowest']['worker_ms'] for r in worker if r.get('slowest')),default=None),
                cycles=sum('missed' in r for r in worker),
                e2e_passed=bool(summary['passed'] and summary['restart']),
                load_truncated=truncated,wall_steps=int((np.diff(load[:,0])<=0).sum()),
                late=int((delay>=100).sum()),gaps=int((np.diff(measurement['sequence'])!=1).sum()),
                interval_max=float(intervals.max()),uncertainty=measurement.get('uncertainty'),
                p95=float(np.percentile(delay,95)),maximum=float(delay.max()),passed=bool(passed),
                evidence=str(path))


def generate(folder):
    part = read(folder/'part01.json')
    previous = read(Path('work/lab-next5/eval-pQkNCQ/part01.json'))
    if (part['tokens']!=previous['tokens'] or len(set(part['tokens']))!=184
            or part['pooled']['before']!=previous['pooled']['after']):
        raise ValueError('Part 1 baseline mismatch')
    models = dict(VRU=previous['pooled']['before'],Rare=part['pooled']['before'],Student=part['pooled']['after'])
    names = ['vru','rare','student','local']
    runs = {name:read(folder/name/'stream.json') for name in names}
    expected = [previous['sha256']['before'],part['sha256']['before'],part['sha256']['after'],part['sha256']['after']]
    if [r['sha256'] for r in runs.values()]!=expected or runs['student']['mentor_sha256']!=expected[0]:
        raise ValueError('Checkpoint mismatch')
    if [r['local_radar'] for r in runs.values()]!=[False,False,False,True]:
        raise ValueError('Unexpected radar configuration')
    if not np.array_equal(*(np.load(folder/k/'stream-labels.npy',mmap_mode='r') for k in ('student','local'))):
        raise ValueError('Radar-only change altered occupancy')
    base,new = models['Rare'],models['Student']
    quality = dict(miou=new['semantic_miou']>base['semantic_miou'],
                   pedestrian_recall=pedestrian(new)[0]>=pedestrian(models['VRU'])[0],
                   pedestrian_fp=pedestrian(new)[1]<=pedestrian(base)[1])
    for i in (2,6,7):
        old = [m['per_class_semantic'][i-1]['iou'] for m in (models['VRU'],base)]
        row = new['per_class_semantic'][i-1]
        quality[row['name']] = row['iou']>max(old)
    lines = ['# Trainval Part 1 · 184 frame trên 23 cảnh','',
             'VRU và Rare là hai mốc đối chiếu. Student dùng hai mạng hướng dẫn khi huấn luyện. Chỉ một mạng chạy khi suy luận. Part 1 đã được dùng để phân tích lỗi.','']
    def table(head,rows):
        lines.extend('| '+' | '.join(map(str,r))+' |' for r in [head,['---']*len(head),*rows])
        lines.append('')
    table(['Mô hình','IoU %','mIoU %','Recall người đi bộ %','FP voxel người đi bộ'],
          [[k,round(100*m['occupancy_iou'],3),round(100*m['semantic_miou'],3),
            round(100*pedestrian(m)[0],3),pedestrian(m)[1]] for k,m in models.items()])
    rows = []
    for x,y,z in zip(*(m['per_class_semantic'] for m in models.values())):
        rows.append([z['name'],*[round(c['iou']*100,4) for c in (x,y,z)],round(100*(z['iou']-y['iou']),4),
                     z['prediction_count']-z['intersection'],z['gt_count']-z['intersection']])
    table(['Lớp','VRU %','Rare %','Student %','Δ điểm % so với Rare','FP mới','FN mới'],rows)
    lines.extend(['## Mini · 81 frame và 26 cửa sổ','',
                  'Local dùng cùng Student với lựa chọn vùng radar gần. Đo cảnh báo chướng ngại trên 78 hành lang gốc và 312 hành lang dịch ngang. Kiểm tra sau khi đóng băng dự đoán, ngoài phép đo latency. Số sự kiện này khác số voxel FP và chưa đo va chạm thực tế.',''])
    def flow(r):
        return r['future']['flow']['pooled_dynamic_epe_mps']
    table(['Mô hình','mIoU %','EPE m/s','ADE m','FDE m','p95 ms','Trễ'],
          [[k,round(r['metrics']['all']['semantic_miou']*100,4),round(flow(r),5),
            *[round(r['future']['flow'][v],5) for v in ('ADE_m','FDE_m')],
            round(r['schedule']['response_ms']['p95'],2),r['schedule']['missed']] for k,r in runs.items()])
    table(['Mô hình','Hành lang','Loại','TP','FP','FN','TN','Không quan sát'],
          [[k,g,mode,*[v[mode][key] for key in ('tp','fp','fn','tn','unobserved')]]
           for k,r in runs.items() for g,v in r['future']['alerts'].items() for mode in ('raw','priority')])
    checks = {}
    for k in ('student','local'):
        r = runs[k]
        checks[k] = dict(**quality, epe=flow(r)<min(flow(runs['rare']),flow(runs['vru'])),
                         alerts=all(no_extra_alerts(runs[ref]['future']['alerts'],r['future']['alerts'])
                                    for ref in ('rare','vru')),
                         deadline=max(x['response_ms'] for x in r['frames'])<100)
    lines.extend(['## Điều kiện đạt','',
                  'So với Rare, yêu cầu tăng mIoU và không tăng FP người đi bộ. Recall người đi bộ phải đạt ít nhất mức VRU. IoU ba lớp ưu tiên và EPE phải tốt hơn cả hai mốc. Cả FP và FN cảnh báo không được tăng trên từng nhóm hành lang so với từng mốc. Deadline xét mọi frame GPU.',''])
    table(['Kiểm tra','Student','Local'],[[key,*['Đạt' if v[key] else 'Chưa đạt' for v in checks.values()]]
                                          for key in checks['student']])
    web = {}
    failed = []
    for name in names:
        pointer = folder/('web-'+name+'.txt')
        if not pointer.exists():
            continue
        qa = folder/pointer.read_text().strip()
        if (qa/'complete').exists():
            web[name] = browser(qa,runs[name])
        else:
            failed.append(name)
            lines.append(f'Không đạt E2E {name}. Xem {qa}/loaded.log.')
    if web:
        table(['Next.js có tải','Frame','Hz','p95 ms','Max ms','CPU tương đương số lõi','Đạt'],
              [[k,*[round(v[x],3) for x in ('frames','hz','p95','maximum','cpu_cores')],v['passed']] for k,v in web.items()])
    else:
        lines.append('Chưa có phép đo trình duyệt hoàn tất.')
    (folder/'comparison.md').write_text('\n'.join(lines)+'\n')
    (folder/'checks.json').write_text(json.dumps(dict(checks=checks,web=web,failed=failed),indent=2,allow_nan=False))
    print('\n'.join(lines))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    generate(parser.parse_args().folder)
