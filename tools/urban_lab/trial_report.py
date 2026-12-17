"""Audit pooled semantics, mini trajectories and browser timings across v1–v8."""
from pathlib import Path
import hashlib
import json
import numpy as np

from .student_report import alert_delta, scene_intervals
from .transfer_report import browser, pedestrian, read


def report(root):
    previous = [Path('work')/name for name in (
        'lab-next7/eval-NfSpRm','lab-next8/eval-r0iGxy','lab-next9/eval-GsBNOf',
        'lab-next10/eval-HmutN1','lab-next11/eval-v96d4h')]
    ref = read(previous[-1]/'part01.json')
    metrics = {'v1':ref['pooled']['before']}
    runs = {'v1':read(previous[-1]/'before/stream.json')}
    web = {}
    bounds = []
    for i,p in enumerate(previous+[root/'v7',root/'v8'],2):
        key = f'v{i}'
        part = read(p/'part01.json')
        baseline = 'v1' if i<=6 else 'v6'
        if (part['tokens']!=ref['tokens'] or len(set(part['tokens']))!=184
                or part['pooled']['before']!=metrics[baseline]
                or part['sha256']['before']!=runs[baseline]['sha256']):
            raise ValueError('Unpaired baseline '+key)
        metrics[key] = part['pooled']['after']
        for name in (['after','weighted'] if i<=6 else ['']):
            run = read(p/name/'stream.json')
            if run['sha256']!=part['sha256']['after']:
                raise ValueError('Wrong checkpoint '+key)
            if ([f['token'] for f in run['frames']]!=[f['token'] for f in runs['v1']['frames']]
                    or run['future']['tokens']!=runs['v1']['future']['tokens']):
                raise ValueError('Different mini frames')
            runs[key+(' W' if name=='weighted' else '')] = run
        if i<=6:
            for mode,tag in [('before','v1'),('after',key),('weighted',key+' W')]:
                pointer = p/f'web-{mode}.txt'
                if pointer.exists() and (mode!='before' or i==6):
                    web[tag] = browser(p/pointer.read_text().strip(),runs[tag])
        else:
            if (run['sha256']!=hashlib.sha256((root/(key+'.pt')).read_bytes()).hexdigest()
                    or run['lidar_gate']!=(i==8)
                    or not all(run[k] for k in ('weighted_radar','adaptive_radar','motion_guard',
                                                 'propagate','foliage_filter','spatial'))):
                raise ValueError('Unexpected experiment switches')
            ci = scene_intervals(part)
            for j,m in [(0,'mIoU'),(2,'bicycle'),(6,'motorcycle'),(7,'pedestrian')]:
                bounds.append([key,m,*[round(float(x),5) for x in ci[j]]])
            for qa in sorted(root.glob('qa-'+key+'-*')):
                try:
                    result = browser(qa,run)
                    result['passed'] &= (qa/'complete').exists()
                except (FileNotFoundError,StopIteration,IndexError,KeyError):
                    result = dict(passed=False,evidence=str(qa))
                web[qa.name] = result

    has_flow = (root/'v9/stream.json').exists()
    if has_flow:
        run = read(root/'v9/stream.json')
        if (run['sha256']!=runs['v8']['sha256'] or not run['diagonal'] or
                run['adaptive_radar'] or run['motion_guard'] or not run['propagate'] or
                not run['weighted_radar'] or run['future']['tokens']!=runs['v8']['future']['tokens']
                or [f['token'] for f in run['frames']]!=[f['token'] for f in runs['v8']['frames']]
                or not np.array_equal(*(np.load(root/k/'stream-labels.npy',mmap_mode='r') for k in ('v8','v9')))):
            raise ValueError('Flow-only experiment differs from v8 input')
        runs['v9'] = run
        for qa in sorted(root.glob('qa-v9-*')):
            try:
                result = browser(qa,run)
                result['passed'] &= (qa/'complete').exists()
            except (FileNotFoundError,StopIteration,IndexError,KeyError):
                result = dict(passed=False,evidence=str(qa))
            web[qa.name] = result
    lines = ['# Student · nuScenes và Next.js','',
             'Trainval Part 1 có 184 frame trên 23 cảnh. V7 ghép điểm người đi bộ v4 với nhánh xe hai bánh v5. V8 thêm kiểm tra chiều cao LiDAR. Cả hai dùng cấu hình radar và hậu xử lý của v6 Weighted. Không huấn luyện lại.','']
    def table(header,rows):
        for row in [header,['---']*len(header),*rows]:
            lines.append('| '+' | '.join(map(str,row))+' |')
        lines.append('')
    if has_flow:
        lines.extend(['V9 dùng nguyên checkpoint v8, chỉ thay bước tính vận tốc bằng trọng số Gaussian và 8 ô lân cận. Đã kiểm tra nhãn semantic của 81 frame mini trùng khớp. Bảng Trainval dùng kết quả v8, không có lần đo semantic độc lập cho v9.',''])
    def pct(x):
        return f'{100*x:.4f}'
    rows = []
    for j in range(16):
        a = [m['per_class_semantic'][j] for m in metrics.values()]
        if len({(r['name'],r['gt_count']) for r in a})!=1:
            raise ValueError('Mismatch in label support')
        rows.append([a[0]['name'],*[pct(r['iou']) for r in a]])
    rows.append(['mIoU',*[pct(m['semantic_miou']) for m in metrics.values()]])
    table(['IoU %',*metrics],rows)
    table(['Bản','Occupancy IoU %','Recall người đi bộ %','FP người đi bộ','TP người đi bộ'],
          [[k,pct(m['occupancy_iou']),pct(pedestrian(m)[0]),pedestrian(m)[1],
            m['per_class_semantic'][6]['intersection']] for k,m in metrics.items()])
    lines.extend(['## Phân tích voxel theo lớp',''])
    for k,m in metrics.items():
        lines.extend([f'### {k}',''])
        table(['Lớp','TP','FP','FN','Precision %','Recall %'],
              [[c['name'],c['intersection'],c['prediction_count']-c['intersection'],
                c['gt_count']-c['intersection'],
                pct(c['intersection']/c['prediction_count']) if c['prediction_count'] else '—',
                pct(c['intersection']/c['gt_count']) if c['gt_count'] else '—']
               for c in m['per_class_semantic']])
    lines.extend(['Khoảng bootstrap 95% theo cặp cảnh so với v6, 5.000 lần. Tập đã được dùng phân tích lỗi nhiều lần.',''])
    table(['Bản','Chỉ số','Cận dưới (điểm %)','Cận trên (điểm %)'],bounds)
    lines.extend(['## Mini · 81 frame và 26 cửa sổ','',
                  'W là Weighted. FP/FN tính cho 312 sự kiện dịch ngang. Cột cuối đếm số FN ưu tiên phát sinh so với v6 Weighted.',''])
    rows = []
    deltas = {}
    for k,r in runs.items():
        d = alert_delta(runs['v6 W']['future']['alerts'],r['future']['alerts'])
        deltas[k] = d
        rows.append([k,*[round(r['future']['flow'][x],6) for x in ('pooled_dynamic_epe_mps','ADE_m','FDE_m')],
                     round(r['schedule']['response_ms']['p95'],2),r['schedule']['missed'],
                     *[d[g][c]['after'] for g in ('shifted_event','shifted_priority_event') for c in ('fp','fn')],
                     d['shifted_priority_event']['fn']['added']])
    table(['Bản','EPE m/s','ADE m','FDE m','GPU p95 ms','Trễ','FP thô','FN thô','FP ưu tiên','FN ưu tiên','FN mới'],rows)
    lines.extend(['## Kiểm tra so với các mốc đã đặt sau v5',''])
    checks = {}
    for k in ['v6 W','v7','v8']+(['v9'] if has_flow else []):
        m = metrics['v8' if k=='v9' else k.split()[0]]
        f = runs[k]['future']['flow']
        checks[k] = {
            'mIoU > v4':m['semantic_miou']>metrics['v4']['semantic_miou'],
            'IoU xe đạp ≥ v5':m['per_class_semantic'][1]['iou']>=metrics['v5']['per_class_semantic'][1]['iou'],
            'IoU xe máy ≥ v5':m['per_class_semantic'][5]['iou']>=metrics['v5']['per_class_semantic'][5]['iou'],
            'IoU người đi bộ > v4':m['per_class_semantic'][6]['iou']>metrics['v4']['per_class_semantic'][6]['iou'],
            'Recall người đi bộ ≥ VRU':pedestrian(m)[0]>=pedestrian(read(Path('work/lab-next4/trainval_part01.json'))['pooled']['after'])[0],
            'FP người đi bộ ≤ v1':pedestrian(m)[1]<=pedestrian(metrics['v1'])[1],
            'EPE < v2 W':f['pooled_dynamic_epe_mps']<runs['v2 W']['future']['flow']['pooled_dynamic_epe_mps'],
            'ADE < v2':f['ADE_m']<runs['v2']['future']['flow']['ADE_m'],
            'FDE ≤ v5 W':f['FDE_m']<=runs['v5 W']['future']['flow']['FDE_m'],
            'FP ưu tiên dịch ngang ≤ 15':deltas[k]['shifted_priority_event']['fp']['after']<=15,
            'Không phát sinh FN so với v5 W':all(g['fn']['added']==0 for g in alert_delta(
                runs['v5 W']['future']['alerts'],runs[k]['future']['alerts']).values())}
    table(['Tiêu chí',*checks],[[q,*['Đạt' if d[q] else 'Chưa đạt' for d in checks.values()]] for q in checks['v6 W']])
    lines.extend(['## Next.js dưới tải CPU','',
                  'Mỗi lượt dùng replay preload. P95 và max là cận trên độ trễ hiển thị. Các lần đo khác thời điểm.',''])
    table(['Lượt','Frame','Hz','P95 ms','Max ms','≥100 ms','Đứt chuỗi','E2E đạt','Cả lượt đạt'],
          [[k,*[round(v[q],3) if q in v else '—' for q in ('frames','hz','p95','maximum','late','gaps')],
            v.get('e2e_passed',v['passed']),v['passed']]
           for k,v in web.items()])
    (root/'comparison.md').write_text('\n'.join(lines)+'\n')
    (root/'audit.json').write_text(json.dumps(dict(web=web,checks=checks,vs_v6_weighted=deltas),indent=2,allow_nan=False))
    print('\n'.join(lines))


if __name__=='__main__':
    report(Path(Path('work/lab-next12/latest').read_text().strip()))
