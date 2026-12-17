"""Paired Student v1/v2 metrics and explicit go/no-go checks. Never publish a model."""
from pathlib import Path
import json
import sys

import numpy as np
from .transfer_report import read, browser, pedestrian


def alert_delta(old,new):
    """Count new errors separately from errors fixed on exactly the same events."""
    changes = {}
    for group,n in [('original',78),('shifted',312)]:
        def indexed(data):
            rows = data[group]['events']
            d = {(r['token'],r['horizon'],r['offset']):r for r in rows}
            if len(rows)!=n or len(d)!=n:
                raise ValueError('Unexpected event coverage')
            return d
        x,y = indexed(old),indexed(new)
        if x.keys()!=y.keys():
            raise ValueError('Mismatched corridor windows')
        for mode in ('event','priority_event'):
            def truth(v):
                return None if v is None else v in ('tp','fn')
            if any(truth(x[k][mode])!=truth(y[k][mode]) or
                   x[k]['valid_voxels']!=y[k]['valid_voxels'] for k in x):
                raise ValueError('Mismatched corridor ground truth')
            changes[group+'_'+mode] = {
                code:dict(before=sum(r[mode]==code for r in x.values()),
                          after=sum(r[mode]==code for r in y.values()),
                          added=sum(y[k][mode]==code and x[k][mode]!=code for k in x),
                          fixed=sum(y[k][mode]!=code and x[k][mode]==code for k in x))
                for code in ('fp','fn')}
    return changes


def scene_intervals(part, samples=5000):
    """Paired scene bootstrap of pooled per-class IoUs and 16-class mIoU."""
    scenes = list(part['by_scene'].values())
    weights = np.random.default_rng(42).multinomial(len(scenes),np.full(len(scenes),1/len(scenes)),size=samples)
    scores = []
    for variant in ('before','after'):
        matrices = np.asarray([s[variant]['confusion_matrix'] for s in scenes],dtype=np.int64)
        if not np.array_equal(matrices.sum(0),part['pooled'][variant]['confusion_matrix']):
            raise ValueError('Scene totals differ from pooled counts')
        tp = matrices.diagonal(axis1=1,axis2=2)
        union = weights @ (matrices.sum(1)+matrices.sum(2)-tp)[:,1:]
        iou = (weights @ tp[:,1:])/np.maximum(1,union)
        scores.append(np.column_stack([iou.mean(1),iou]))
    return np.percentile(100*(scores[1]-scores[0]),[2.5,97.5],axis=0).T


def generate(folder):
    part = read(folder/'part01.json')
    prev = read(Path('work/lab-next6/eval-YkFFXP/part01.json'))
    vru = read(Path('work/lab-next4/trainval_part01.json'))['pooled']['after']
    if (part['tokens']!=prev['tokens'] or len(set(part['tokens']))!=184
            or part['pooled']['before']!=prev['pooled']['after']):
        raise ValueError('Part 1 reference mismatch')
    a,b = part['pooled']['before'],part['pooled']['after']
    names = ['before','after','weighted']
    runs = {k:read(folder/k/'stream.json') for k in names}
    old = runs['before']
    version = {'lab-next7':'v2','lab-next8':'v3','lab-next9':'v4','lab-next10':'v5','lab-next11':'v6'}.get(folder.parent.name)
    if not version:
        raise ValueError('Unexpected Student version for this run')
    if old['sha256'] != part['sha256']['before']:
        raise ValueError('Student mismatch')
    for k,r in runs.items():
        if (r.get('selective',False)!=(version!='v2' and k!='before') or
                r.get('guard_neighbors',False)!=(version!='v2' and k!='before') or
                r.get('anchored',False)!=(version in ('v4','v5','v6') and k!='before') or
                r.get('adaptive_radar',False)!=(version in ('v4','v5','v6') and k=='weighted') or
                r.get('spatial',False)!=(version in ('v5','v6') and k!='before') or
                r.get('edge_guard',False)!=(version in ('v5','v6') and k!='before') or
                r.get('foliage_filter',False)!=(version=='v6' and k!='before') or
                r.get('propagate',False)!=(version=='v6' and k=='weighted') or
                r.get('motion_guard',False)!=(version in ('v5','v6') and k=='weighted')):
            raise ValueError('Unexpected head or alert configuration')
        if k!='before' and (not r['refined'] or r['init_sha256']!=old['sha256']
                            or r['sha256']!=part['sha256']['after']):
            raise ValueError('Wrong student lineage')
        if (r['weighted_radar']!=(k=='weighted') or r['depth_support']!=(k!='before')
                or r['local_radar'] or r['radar_shrink']):
            raise ValueError('Wrong experiment switches')
    if not np.array_equal(*(np.load(folder/k/'stream-labels.npy',mmap_mode='r') for k in names[1:])):
        raise ValueError('Flow experiment changed semantic output')
    checks = dict(miou=b['semantic_miou']>a['semantic_miou'],
                  recall_vru=pedestrian(b)[0]>=pedestrian(vru)[0],
                  fp_student=pedestrian(b)[1]<=pedestrian(a)[1],
                  fp_rare=pedestrian(b)[1]<=pedestrian(prev['pooled']['before'])[1])
    lines = ['# Student · so sánh trước và sau','',
             f'Trainval Part 1, 184 frame đã dùng để phân tích lỗi. Cần kiểm chứng thêm trên cảnh độc lập. Before là Student v1, after là Student {version} và weighted là {version} dùng radar có trọng số theo khoảng cách.','']
    def table(header,rows):
        lines.extend('| '+' | '.join(map(str,z))+' |' for z in [header,['---']*len(header),*rows])
        lines.append('')
    if version in ('v4','v5','v6'):
        lines.extend(['Weighted giữ vận tốc đồng thuận khi có nhiều phản hồi chuyển động nhất quán.',''])
    def pct(v):
        return round(100*v,4)
    intervals = scene_intervals(part)
    lines.extend([f'Khoảng bootstrap 95% cho chênh lệch so với v1, lấy mẫu lại theo cặp trên {len(part["by_scene"])} cảnh, 5.000 lần. Chỉ mang tính thăm dò vì đã dùng các cảnh này để phân tích lỗi.',''])
    table(['Chỉ số','Cận dưới (điểm %)','Cận trên (điểm %)'],
          [[name,*[round(float(v),5) for v in intervals[i]]] for i,name in
           [(0,'mIoU'),(2,'bicycle'),(6,'motorcycle'),(7,'pedestrian')]])
    prior_runs = {}
    if version in ('v3','v4','v5','v6'):
        history = {'v1':a}
        for tag,root in [('v2','lab-next7/eval-NfSpRm'),('v3','lab-next8/eval-r0iGxy'),('v4','lab-next9/eval-GsBNOf'),('v5','lab-next10/eval-HmutN1')]:
            if tag==version:
                break
            older = read(Path('work')/root/'part01.json')
            if (older['tokens']!=part['tokens'] or older['pooled']['before']!=a or
                    older['sha256']['before']!=old['sha256']):
                raise ValueError('Historical comparison is not paired')
            history[tag] = older['pooled']['after']
            for variant in ('after','weighted'):
                data = read(Path('work')/root/variant/'stream.json')
                if data['sha256']!=older['sha256']['after']:
                    raise ValueError('Historical mini checkpoint mismatch')
                prior_runs[tag+' '+variant] = data
        history[version] = b
        lines.extend(['## IoU theo phiên bản trên cùng tập frame',''])
        by_class = [m['per_class_semantic'] for m in history.values()]
        series = []
        for group in zip(*by_class,strict=True):
            if len({(x['name'],x['gt_count']) for x in group})!=1:
                raise ValueError('Historical class mismatch')
            series.append([group[0]['name'],*[pct(x['iou']) for x in group],
                           pct(group[-1]['iou']-group[-2]['iou'])])
        series.append(['mIoU',*[pct(m['semantic_miou']) for m in history.values()],
                       pct(b['semantic_miou']-list(history.values())[-2]['semantic_miou'])])
        table(['Lớp',*history,'Δ so với bản liền trước (điểm %)'],series)
        lines.extend(['### Phân bố voxel đúng của nhóm VRU theo cảnh',''])
        scene_rows = []
        for idx in (1,5,6):
            pairs = [(r['before']['per_class_semantic'][idx],r['after']['per_class_semantic'][idx])
                     for r in part['by_scene'].values()]
            supported = [(x,y) for x,y in pairs if x['gt_count']]
            scene_rows.append([by_class[0][idx]['name'],len(supported),
                              *[sum(pair[i]['intersection']>0 for pair in supported) for i in (0,1)],
                              *[sum(pair[i]['intersection'] for pair in supported) for i in (0,1)]])
        table(['Lớp','Cảnh có GT','Cảnh có TP v1','Cảnh có TP mới','TP v1','TP mới'],scene_rows)
    table(['Mô hình','IoU %','mIoU %','Recall người đi bộ %','FP người đi bộ'],
          [[n,pct(m['occupancy_iou']),pct(m['semantic_miou']),pct(pedestrian(m)[0]),pedestrian(m)[1]]
           for n,m in [('VRU',vru),('Rare',prev['pooled']['before']),('before',a),('after',b)]])
    rows = []
    for x,y in zip(a['per_class_semantic'],b['per_class_semantic']):
        if y['label'] in (2,6,7):
            checks[y['name']] = y['iou']>x['iou']
        rows.append([x['name'],pct(x['iou']),pct(y['iou']),pct(y['iou']-x['iou']),
                     *[str(x[q]-x['intersection'])+' → '+str(y[q]-y['intersection'])
                       for q in ('prediction_count','gt_count')]])
    table(['Lớp','IoU cũ %','IoU mới %','Δ điểm %','FP voxel','FN voxel'],rows)
    def rate(row,key):
        return pct(row['intersection']/row[key]) if row[key] else '—'
    table(['Lớp','GT voxel','Precision cũ %','Precision mới %','Recall cũ %','Recall mới %'],
          [[x['name'],x['gt_count'],*[rate(m,key) for key in ('prediction_count','gt_count') for m in (x,y)]]
           for x,y in zip(a['per_class_semantic'],b['per_class_semantic'])])
    lines.extend(['## Mini · 81 frame, 26 cửa sổ','',
                  'Kiểm tra hành lang sau khi đóng băng dự đoán, ngoài độ trễ hiển thị. Event là cảnh báo thô, priority_event là cảnh báo ưu tiên. Gốc có 78 sự kiện và dịch ngang có 312 sự kiện. Không dùng để điều khiển xe.',''])
    flow_keys = ('pooled_dynamic_epe_mps','pooled_moving_epe_mps','pooled_stationary_dynamic_epe_mps','ADE_m','FDE_m')
    trajectory = []
    for name,data in [('v1',old),*prior_runs.items(),(version,runs['after']),(version+' weighted',runs['weighted'])]:
        if ([f['token'] for f in data['frames']]!=[f['token'] for f in old['frames']]
                or data['future']['tokens']!=old['future']['tokens']):
            raise ValueError('Mismatched mini sequence')
        d = alert_delta(old['future']['alerts'],data['future']['alerts'])
        trajectory.append([name,*[round(data['future']['flow'][q],6) for q in (flow_keys[0],'ADE_m','FDE_m')],
                           *[d[g][c]['after'] for g in ('shifted_event','shifted_priority_event') for c in ('fp','fn')],
                           d['shifted_priority_event']['fn']['added'],d['shifted_priority_event']['fn']['fixed']])
    table(['Mini','EPE m/s','ADE m','FDE m','FP thô dịch','FN thô dịch','FP ưu tiên dịch','FN ưu tiên dịch',
           'FN ưu tiên mới so với v1','FN ưu tiên đã sửa'],trajectory)
    table(['Mini','mIoU %','EPE','EPE động đang chạy','EPE động đứng yên','ADE','FDE','p95 ms','Trễ'],
          [[k,pct(r['metrics']['all']['semantic_miou']),*[round(r['future']['flow'][q],5) for q in flow_keys],
            round(r['schedule']['response_ms']['p95'],2),r['schedule']['missed']] for k,r in runs.items()])
    changes = {}
    misses = []
    web = {}
    for k,r in runs.items():
        pointer = folder/f'web-{k}.txt'
        if pointer.exists():
            qa = folder/pointer.read_text().strip()
            try:
                web[k] = browser(qa,r)
            except (OSError,StopIteration,IndexError,KeyError,json.JSONDecodeError):
                if (qa/'complete').exists():
                    raise
                web[k] = dict(passed=False,evidence=str(qa))
            if not (qa/'complete').exists():
                web[k]['passed'] = False
        if k=='before':
            continue
        delta = alert_delta(old['future']['alerts'],r['future']['alerts'])
        changes[k] = delta
        if version=='v6':
            v5 = prior_runs['v5 weighted']
            if r['pedestrian_parent']!=v5['sha256']:
                raise ValueError('Unexpected pedestrian parent')
            versus = alert_delta(v5['future']['alerts'],r['future']['alerts'])
            checks[k+'_no_added_fn_vs_v5_weighted'] = all(v['fn']['added']==0 for v in versus.values())
            checks[k+'_preserve_fde_v5'] = r['future']['flow']['FDE_m']<=v5['future']['flow']['FDE_m']
        if version in ('v5','v6'):
            checks[k+'_ade_vs_v2'] = r['future']['flow']['ADE_m']<prior_runs['v2 after']['future']['flow']['ADE_m']
            checks[k+'_fde_vs_v2_weighted'] = r['future']['flow']['FDE_m']<prior_runs['v2 weighted']['future']['flow']['FDE_m']
            v4 = prior_runs['v4 weighted']
            compare = alert_delta(v4['future']['alerts'],r['future']['alerts'])
            checks[k+'_no_added_fn_vs_v4_weighted'] = all(v['fn']['added']==0 for v in compare.values())
            checks[k+'_miou_vs_v4'] = b['semantic_miou']>history['v4']['semantic_miou']
        for group in ('original','shifted'):
            previous = {(e['token'],e['horizon'],e['offset']):e for e in old['future']['alerts'][group]['events']}
            for e in r['future']['alerts'][group]['events']:
                key = e['token'],e['horizon'],e['offset']
                for mode in ('event','priority_event'):
                    if e[mode]=='fn' and previous[key][mode]!='fn':
                        misses.append([k,group,mode,key[0],key[1]*.5,key[2]])
        checks[k+'_epe'] = r['future']['flow'][flow_keys[0]] < old['future']['flow'][flow_keys[0]]
        # Frozen full-precision v2 weighted reference from eval-NfSpRm on mini.
        checks[k+'_beats_v2_weighted_epe'] = r['future']['flow'][flow_keys[0]] < .5284115845804997
        checks[k+'_priority_fp_15'] = delta['shifted_priority_event']['fp']['after']<=15
        checks[k+'_gpu'] = max(row['response_ms'] for row in r['frames'])<100
        checks[k+'_no_added_fn'] = all(v['fn']['added']==0 for v in delta.values())
        checks[k+'_less_fp'] = (all(v['fp']['after']<=v['fp']['before'] for v in delta.values())
            and any(v['fp']['after']<v['fp']['before'] for g,v in delta.items() if g.endswith('priority_event')))
        checks[k+'_web'] = web.get(k,{}).get('passed')
    table(['Mô hình','Hành lang','Loại','Trước','Sau','Mới phát sinh','Đã sửa'],
          [[k,g,c,*v.values()] for k,d in changes.items() for g,row in d.items() for c,v in row.items()])
    if misses:
        lines.extend(['### Ca bỏ sót mới so với Student v1',''])
        table(['Model','Nhóm','Loại','Token','Dự báo (s)','Lệch (m)'],misses)
    table(['Next.js có tải','Frame','Hz','p95 ms','Max ms','≥100 ms','Đứt chuỗi','Khoảng cách max ms','Đạt','Log'],
          [[k,*[round(v[q],3) if q in v else '—' for q in ('frames','hz','p95','maximum','late','gaps','interval_max')],
            v['passed'],v['evidence']] for k,v in web.items()])
    lines.append('Đòi hỏi không phát sinh ca bỏ sót mới, FP không tăng trong từng nhóm và giảm ít nhất một nhóm ưu tiên. Recall so với VRU. Giữ cả hai mốc FP voxel người đi bộ của Student cũ và Rare.')
    lines.append('')
    table(['Kiểm tra','Kết quả'],[[k,'Chưa đo' if v is None else 'Đạt' if v else 'Chưa đạt'] for k,v in checks.items()])
    (folder/'comparison.md').write_text('\n'.join(lines)+'\n')
    (folder/'checks.json').write_text(json.dumps(dict(checks=checks,web=web,alerts=changes),indent=2,allow_nan=False))
    print('\n'.join(lines))


if __name__=='__main__':
    generate(Path(sys.argv[1]))
