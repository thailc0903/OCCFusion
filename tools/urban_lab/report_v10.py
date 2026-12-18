"""Rebuild the v9 / v10 report using paired Part 1 and mini predictions."""
from pathlib import Path
import json
import hashlib

from .student_report import alert_delta, scene_intervals
from .transfer_report import read, browser

ROOT = Path('work/lab-next13')
PREV = Path('work/lab-next12/eval-rBa7Ce')


def generate(root=ROOT, previous=PREV, ref='v9', candidate='v10f', pattern='v10?', prior_qa=()):
    parent = read(previous/('v8' if ref=='v9' else ref)/'part01.json')
    runs = {ref:read(previous/ref/'stream.json')}
    baseline = runs[ref]
    summaries = {ref:parent['pooled']['after']}
    audit = {}
    for folder in sorted(root.glob(pattern)):
        if not (folder/'part01.json').exists():
            continue
        name = folder.name
        run = read(folder/'stream.json')
        data = read(folder/'part01.json')
        if (data['tokens']!=parent['tokens'] or data['pooled']['before']!=summaries[ref]
            or data['sha256']!={'before':baseline['sha256'],'after':run['sha256']}
            or hashlib.sha256((folder/'model.pt').read_bytes()).hexdigest()!=run['sha256']
            or any(run[k]!=baseline[k] for k in ('history','mirror','free_bias','dynamic_bias',
                'cuda_graph','robust_radar','consensus','weighted_radar','diagonal','device','train_frames'))
            or run['future']['tokens']!=baseline['future']['tokens']
            or [r['token'] for r in baseline['frames']]!=[r['token'] for r in run['frames']]):
            raise ValueError('Unpaired results')
        runs[name] = run
        summaries[name] = data['pooled']['after']
        audit[name] = dict(ci_pp=scene_intervals(data).tolist(),
                           alerts=alert_delta(baseline['future']['alerts'],run['future']['alerts']))
        print(name,audit[name]['ci_pp'][0],audit[name]['alerts']['shifted_priority_event'])
    web = {}
    for folder in [*prior_qa,*sorted(root.glob('qa-*'))]:
        name = folder.name.split('-')[1]
        try:
            seconds = int((folder/'seconds').read_text())
            result = browser(folder,runs[name],seconds)
            result['seconds'] = seconds
            result['passed'] &= (folder/'complete').exists()
            if name!=ref:
                proof = read(root/name/'verified.json')
                result['passed'] &= proof==dict(sha256=runs[name]['sha256'],matched=81*200*200*16)
            web[folder.name] = result
        except (StopIteration,FileNotFoundError,IndexError,KeyError) as err:
            web[folder.name] = dict(passed=False,error=repr(err))
    print({k:{x:r.get(x) for x in ('frames','hz','late','maximum','passed')} for k,r in web.items()})
    (root/'audit.json').write_text(json.dumps(dict(paired=audit,web=web),indent=2))
    lines = [f'# Student {pattern[:-1]} và {ref}','',
             f"Trainval Part 1 có {len(parent['tokens'])} frame thuộc {len(parent['by_scene'])} cảnh. "
             "Tập này đã được dùng nhiều lần để chọn cấu hình. Khoảng bootstrap 95% lấy mẫu lại theo cảnh, chỉ có tính mô tả.",
             "Các giá trị IoU và recall tính theo % voxel. FP và FN trong bảng lớp là số voxel.",'']
    def table(title,header,rows):
        lines.extend(['## '+title,'',' | '.join(header),' | '.join(['---']*len(header))])
        for row in rows:
            lines.append(' | '.join(f'{x:.5f}' if isinstance(x,float) else str(x) for x in row))
        lines.append('')
    table('Part 1',['Bản','mIoU','Occ IoU','Δ mIoU (điểm %)','CI thấp','CI cao'],
          [[k,100*r['semantic_miou'],100*r['occupancy_iou'],100*(r['semantic_miou']-summaries[ref]['semantic_miou']),
            *(audit[k]['ci_pp'][0] if k in audit else ['—','—'])] for k,r in summaries.items()])
    rows = []
    for i,cls in enumerate(summaries[ref]['per_class_semantic']):
        for k,s in summaries.items():
            r = s['per_class_semantic'][i]
            n,t,p = r['gt_count'],r['intersection'],r['prediction_count']
            assert n==cls['gt_count'] and r['name']==cls['name']
            rows.append([r['name'],k,100*r['iou'],100*(r['iou']-cls['iou']),100*t/n if n else '—',
                         100*t/p if p else '—',t,p-t,n-t])
    table('16 lớp',['Lớp','Bản','IoU','Δ IoU','Recall','Precision','TP','FP','FN'],rows)
    rows = []
    alerts = []
    for k,r in runs.items():
        f = r['future']['flow']
        rows.append([k,100*r['metrics']['all']['semantic_miou'],f['pooled_dynamic_epe_mps'],f['ADE_m'],f['FDE_m'],
                     r['timing_ms']['gpu_with_copy_ms']['p95'],r['schedule']['response_ms']['p95'],r['schedule']['missed']])
        for mode,d in alert_delta(baseline['future']['alerts'],r['future']['alerts']).items():
            alerts.append([k,mode,*[d[c][m] for c in ('fp','fn') for m in ('after','added','fixed')]])
    table('Mini · 81 frame, 26 cửa sổ dự báo',['Bản','mIoU','EPE m/s','ADE m','FDE m','GPU p95 ms','Phản hồi p95 ms','Trễ'],rows)
    horizons = []
    for k,r in runs.items():
        f = r['future']['flow']
        for j,step in enumerate(f['by_horizon']):
            events = [e for e in r['future']['alerts']['shifted']['events'] if e['horizon']==j+1]
            horizons.append([k,step['horizon_us']/1e6,step['dynamic_epe_mps'],step['moving_epe_mps'],
                             step['stationary_dynamic_epe_mps'],f['displacement_error_by_horizon_m'][j],
                             *[sum(e['priority_event']==c for e in events) for c in ('fp','fn')]])
    table('Dự báo theo thời gian · lỗi vận tốc m/s và vị trí m',
          ['Bản','Giây','EPE động','Đang chạy','Đang dừng','Vị trí','FP ưu tiên dịch ngang','FN ưu tiên dịch ngang'],horizons)
    table('Chi phí CUDA · '+baseline['device'],['Bản','Tham số','MiB đỉnh','Đầu vào p95 ms','Dự báo p95 ms','Tổng xử lý p95 ms','Phản hồi max ms'],
          [[k,r['parameters'],r['peak_mib'],*[r['timing_ms'][m]['p95'] for m in ('prep_ms','forecast_ms','total_ms')],
            max(f['response_ms'] for f in r['frames'])] for k,r in runs.items()])
    table('Cảnh báo · 78 gốc và 312 dịch ngang',['Bản','Chế độ','FP','FP mới','FP sửa','FN','FN mới','FN sửa'],alerts)
    if candidate in runs:
        def keyed(k):
            return {(e['token'],e['horizon'],e['offset']):e['priority_event']
                    for e in runs[k]['future']['alerts']['shifted']['events']}
        old,new = keyed(ref),keyed(candidate)
        table('Các thay đổi cảnh báo ưu tiên dịch ngang',
              ['Token','Giây','Độ lệch m',ref,candidate],
              [[t,h*.5,o,v,new[t,h,o]] for (t,h,o),v in old.items() if new[t,h,o]!=v])
    table('Next.js · replay đã giải mã, tải nền một lõi CPU',
          ['Lượt','Giây thực','Frame','Hz','p95 ms','p99 ms','Max ms','≥100 ms','Chắc chắn trễ','Đứt chuỗi','Số thứ tự thiếu','Lõi CPU','Đạt'],
          [[k,*[r.get(x,'—') for x in ('elapsed_s','frames','hz','p95','p99','maximum','late','certain_late','gaps','missing','cpu_cores','passed')]] for k,r in web.items()])
    table('Worker · chu kỳ hoàn tất và đối chiếu trình duyệt',
          ['Lượt','Chu kỳ','Max worker ms','Worker trễ','Độ rộng đồng bộ ms','Sequence có cận trên ≥100 ms'],
          [[k,*[r.get(x,'—') for x in ('cycles','worker_max','worker_missed','uncertainty','late_sequences')]]
           for k,r in web.items()])
    for key,r in web.items():
        if r.get('seconds',0)>=1800 and r.get('minutes'):
            table('Nhóm 600 khoảng hiển thị liên tiếp · '+key,['Nhóm','Frame','Hz','p95 ms','Max ms','≥100 ms','Đứt chuỗi'],
                  [[minute[x] for x in ('minute','frames','hz','p95','maximum','late','gaps')]
                   for minute in r['minutes']])
    lines.extend(['V11e dùng kết quả 30 phút đã lưu. V12 dùng dự báo C++ ở mốc 1,5 giây khi hiển thị. Bảng CUDA đo cả ba mốc dự báo bằng NumPy.' if ref=='v11e' else
                  'V10f dùng kết quả 5 phút đã lưu, v11 đo mới trong 30 phút. Thời lượng khác nhau nên không so trực tiếp số lần trễ.' if ref=='v10f' else 'V9 dùng số đo GPU đã lưu. E2E v9 và v10 đều chạy mới. V10 dùng SQLite tạm trên filesystem Linux cho QA và kernel Triton gộp. Vì vậy chênh lệch web phản ánh cả hệ thống.',
                  'Độ trễ là cận trên từ mốc hẹn giờ đến khi trình duyệt quan sát cả hai ảnh đã giải mã. '
                  'Replay lặp lại 81 frame, loại chi phí giải mã cảm biến khỏi phép đo web. Benchmark GPU ở trên tính cả giải mã.',
                  'Hành lang gốc không có ca dương. Các hành lang dịch ngang dùng để kiểm tra áp lực. '
                  'Chỉ dùng cho phân tích nội bộ, cần kỹ sư duyệt.'])
    if (root/'paired.json').exists():
        table('Benchmark xen kẽ · chồng thời gian xử lý radar và GPU',
              ['Bản','Frame','p95 ms','Max ms','Trễ'],
              [[r['name'],len(r['samples']),r['p95'],r['maximum'],r['missed']] for r in read(root/'paired.json')])
    if (root/candidate/'dual.json').exists():
        info = read(root/candidate/'dual.json')
        if info['sha256']!=runs[candidate]['sha256']:
            raise ValueError('Alternate radar weights mismatch')
        table('Thử nghiệm radar ngoại tuyến trên nhãn đã lưu · không nằm trong E2E',
              ['Chế độ','Hành lang ưu tiên','FP','FP mới','FN','FN mới','FN sửa'],
              [[mode,key,*[info[mode][key+'_priority_event'][c][m] for c,m in
                 [('fp','after'),('fp','added'),('fn','after'),('fn','added'),('fn','fixed')]]]
               for mode in ('narrow','dual') for key in ('original','shifted')])
    (root/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    generate()
