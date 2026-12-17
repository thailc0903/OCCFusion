import json,sys,csv,hashlib,re
from pathlib import Path
import numpy as np

root=Path.cwd()
sys.path.insert(0,str(root))
from tools.urban_lab.compare import read, suite, browser_reports, metrics, flow, select
from tools.urban_lab.session_audit import occupancy_forwards
b=Path('work/lab-next1')
g=Path('work/test-suite-a6cATk')
lab=Path('work/urban-lab-tqlAlS')
old=read(Path('docs/EVAL_URBAN_2026-12-16.json'))
out=Path('docs/EVAL_FUSION_2026-12-16')
new_run=Path('work/lab-next2')
data=read(new_run/'paired.json')
lines=[]
def p(t=''):
    lines.append(t)
def table(header,rows):
    p()
    p('| '+' | '.join(header)+' |')
    p('| '+' | '.join(['---']*len(header))+' |')
    for r in rows:
        p('| '+' | '.join(str(x) for x in r)+' |')
    p()
def ms(v):
    return f'{v["median"]:.2f} / {v["p95"]:.2f}'
def rate(x):
    return f'{100*x:.3f}' if x is not None else '—'
def simpleflow(x):
    return [f'{x[k]:.4f}' for k in ('pooled_dynamic_epe_mps','ADE_m','FDE_m','moving_ADE_m','moving_FDE_m')]
def textlog(path):
    return path.read_text(errors='replace')
def short(r):
    return [rate(r['occupancy_iou']),rate(r['semantic_miou'])]
runs=data['runs']
first,last=runs[1],runs[-1]
for r in runs:
    assert hashlib.sha256((Path(r['directory'])/'stream.json').read_bytes()).hexdigest()==r['report_sha256']
assert hashlib.sha256((new_run/'rot.pt').read_bytes()).hexdigest()==last['checkpoint']
checksums=[hashlib.sha256((new_run/k/'stream-labels.npy').read_bytes()).hexdigest() for k in ('chosen','repeat')]
assert checksums[0]==checksums[1]
data['label_sha256']=checksums[0]
data.update(downstream_allowed=False,source='nuScenes v1.0-mini validation',gpu='RTX 3050 Laptop 4 GiB')
p('# Urban ADAS Lab · cập nhật 17/12/2026')
p()
p('Đối chiếu trên RTX 3050 Laptop 4 GiB qua WSL. Dữ liệu nuScenes mini gồm scene-0103 và scene-0916. Tất cả kết quả dành cho phân tích bản ghi, cần kỹ sư xem lại. Không dùng để điều khiển xe.')
p()
p('Mốc Lightweight trước là Dice. Mốc Full Fusion trước lấy từ [báo cáo 16/12](EVAL_URBAN_2026-12-16.md). [Dữ liệu đối chiếu](EVAL_FUSION_2026-12-16.json) lưu kết quả và mã kiểm tra.')
p()
p('**Kết luận** · mIoU tăng từ 9,43% lên 10,13%. EPE giảm từ 0,5553 xuống 0,5348 m/s. Hai lượt cuối cho cùng nhãn trên 81 frame. Cần thêm cảnh độc lập để kiểm tra khả năng khái quát.')
p()
p('## 1. Lightweight và chuyển giao từ OCCFusion')
p()
p('Huấn luyện 323 frame mini_train. Từ checkpoint 96 epoch, tinh chỉnh 48 epoch với nhãn cứng OCCFusion đã kiểm tra SHA-256 trên 186 frame. Chỉ dùng voxel có độ tin cậy ít nhất 0,75 và nhãn trùng GT hoặc GT chưa biết. Bổ sung lật trục khi tăng cường dữ liệu. Huấn luyện tiếp 48 epoch có Dice loss trung bình theo lớp. Không dùng đầu vào tương lai khi suy luận. Đây là đối chiếu thăm dò vì nhiều cấu hình cùng được xem trên hai cảnh validation.')
names=['Gốc 96 epoch','Dice trước','Dice + radar đồng thuận','Hoán đổi trục +0,60','Thêm lấp khe','Lấp khe +0,25','Hoán đổi trục +0,45','Bản chọn','Bản chọn chạy lại']
for x in runs:
    s=read(Path(x['directory'])/'stream.json')
    x.update(timing=s['timing_ms'],schedule=s['schedule'],setup_s=s['setup_s'])
table(['Cấu hình','IoU %','mIoU %','EPE m/s','ADE m','FDE m','ADE động m','FDE động m','p95 ms','Trễ /81'],
      [[n,*short(x),*simpleflow(x['flow']),f'{x["response_ms_p95"]:.2f}',x['missed']] for n,x in zip(names,runs)])
p('IoU và mIoU tính từ ma trận nhầm lẫn gộp 81 frame. Đã kiểm tra lại nhãn, token, tuổi cảm biến và danh sách cửa sổ dự báo. Độ trễ phụ thuộc tải máy. Các lượt chạy khác thời điểm và có thể trùng tải QA.')
p()
p('Huấn luyện thêm 48 epoch với hoán đổi hai trục của BEV, nhãn, vận tốc và bản đồ teacher. Trọng số Dice 1,3. Khi thiếu điểm radar trong vùng 7 × 7, chỉ bổ sung từ vùng 11 × 11 có ít nhất hai điểm và tỷ lệ năng lượng của vận tốc trung bình so với trung bình năng lượng đạt 0,8. Bản chọn dịch logit trống +0,60 và logit động +0,35 trước khi lấy argmax. Bản lấp khe đạt mIoU nhỉnh hơn nhưng EPE và FDE cao hơn. Các thay đổi cùng lúc không cho phép tách riêng đóng góp của từng thành phần.')
table(['Lớp','IoU Dice trước %','IoU sau %','Δ điểm %'],[[k,rate(x),rate(last['class_iou'][k]),f'{100*(last["class_iou"][k]-x):+.3f}'] for k,x in first['class_iou'].items()])
p('Các lớp barrier, construction_vehicle và trailer không có voxel GT trên 81 frame này. IoU 0 khi có dự đoán dương giả không cho biết khả năng tìm đối tượng thật thuộc các lớp đó.')
p()
p('## 2. Dự báo trên 26 cửa sổ')
gpu=read(lab/'urban-gpu/report.json')
cpu=read(lab/'urban/report.json')
audit=read(lab/'urban/audit.json')
data['lab']=dict(gpu=gpu['metrics'],gpu_ms=gpu['timing_ms'],cpu_ms=cpu['timing_ms'],coverage=cpu['coverage'],
                  risk=audit['counts'],priority=audit['priority_counts'],conservative=audit['conservative'],
                  shifted=select(audit['shifted'],'counts','priority_counts'),before=audit['before'],after=audit['after'])
rows=[]
for name,m in gpu['metrics'].items():
    for key,source in [('trước',old['lab']['after']['variants'][name]),('sau',m)]:
        rows.append([name+' '+key,*[rate(v['semantic_miou']) for v in source['occupancy']],*simpleflow(source['flow'])])
for n,x in [('Lightweight Dice trước',first),('Lightweight sau',last)]:
    rows.append([n,*map(rate,x['future_miou']),*simpleflow(x['flow'])])
table(['Nhánh','mIoU +0,5 s %','+1 s %','+1,5 s %','EPE m/s','ADE m','FDE m','ADE động m','FDE động m'],rows)
p('Có 1.262 lượt quỹ đạo gồm 254 di chuyển và 1.008 đứng yên. Các cửa sổ chồng lấn nên không thể xem là các cảnh độc lập. ADE là sai số trung bình qua ba mốc và FDE là sai số tại mốc cuối. Trường flow và occupancy dự báo được cố định trước khi đọc GT tương lai.')
table(['Nhóm','ADE trước m','ADE sau m','FDE trước m','FDE sau m'],[[k,*[f'{x["flow"][prefix+metric+"_m"]:.4f}' for metric in ('ADE','FDE') for x in (first,last)]] for k,prefix in [('Chuyển động','moving_'),('Đứng yên','stationary_')]])
table(['Lab từ cache · ms','GPU trước p50 / p95','GPU sau','CPU sau'],[[k,ms(old['lab']['after']['timing_ms'][k]),ms(v),ms(cpu['timing_ms'][k])] for k,v in gpu['timing_ms'].items()])
p('## 3. Cảnh báo và độ bất định')
rows=[]
for key,title,raw in [('original','Gốc',audit),('shifted','Dịch ngang',audit['shifted'])]:
    for mode,c in [('Mọi giao',raw['counts']),('Ưu tiên cũ',raw['priority_counts']),('Thận trọng',audit['conservative'][key])]:
        t=c['tp']
        rows.append([title,mode,t,c['fp'],c['fn'],c['tn'],rate(t/(t+c['fp'])) if t+c['fp'] else '—',rate(t/(t+c['fn'])) if t+c['fn'] else '—'])
table(['Hành lang','Mức','TP','FP','FN','TN','Precision %','Recall %'],rows)
p('Bộ lọc thận trọng hạ mức các ô cô lập thiếu hỗ trợ, giữ bằng chứng LiDAR, bề mặt thẳng đứng và các lớp dễ tổn thương. Giữ nguyên cảnh báo gốc để đối chiếu. Mốc so sánh không tăng bỏ sót là mọi giao, không phải mức ưu tiên cũ. Hành lang gốc không có dương thật. Hành lang dịch ngang ±3,5 và ±7 m là giả định. Chưa có cơ sở khẳng định tính an toàn ngoài mẫu.')
table(['Coverage %','Trước','Sau'],[[k,rate(old['coverage_after'][k]),rate(v)] for k,v in cpu['coverage'].items()])
table(['Hiệu chuẩn','Chưa hiệu chuẩn','Sau hiệu chuẩn'],[[k,audit['before'][k],audit['after'][k]] for k in ('ece','brier_top1','nll_top1')])
p('Xác suất còn lại ngoài top-1 được chia đều. Mức danh nghĩa 95% vẫn chưa đạt ở tất cả các nhóm. Physics Guard, phép kiểm tra camera và khai thác ca khó nằm ngoài vòng phát nhanh. Không gọi VLM ngoài máy.')
p()
p('## 4. Thời gian xử lý và Next.js')
table(['Lightweight · ms','Trước p50 / p95','Sau p50 / p95'],[[k,ms(first['timing'][k]),ms(last['timing'][k])] for k in last['timing']]+[['Phản hồi',ms(first['schedule']['response_ms']),ms(last['schedule']['response_ms'])]])
p('Phát lại ở 10 Hz từ gói mã hóa trong RAM. Nguồn nuScenes thật lấy mẫu 2 Hz. Phản hồi tính từ lịch nhận gói đến khi có nhãn và ba dự báo trên CPU. Không gồm ghi tệp, GT, web và khởi tạo. Các phân vị xử lý loại frame đầu, phản hồi giữ đủ 81 frame.')
table(['Thời gian ngoài vòng lặp','Trước s','Sau s'],[[k,f'{x:.3f}',f'{y:.3f}'] for k,x,y in [('Khởi tạo',first['setup_s'],last['setup_s']),('Nạp dữ liệu',first['schedule']['preload_s'],last['schedule']['preload_s'])]])
live={}
for label,path in [('Thăm dò 100 ms','urban-qa-ns2d0x2n'),('Chờ frame mới','urban-qa-9h4su14l')]:
    log=Path('work')/path/'playwright.log'
    found=re.search(r'Live response ms (\[.*?\])',textlog(log)) if log.exists() else None
    if found:
        v=json.loads(found[1])
        live[label]=dict(n=len(v),median=float(np.median(v)),p95=float(np.percentile(v,95)),measurements=v)
data['live']=live
table(['Chromium · đo 5 giây','Frame phân biệt','p50 / p95 ms'],[[k,v['n'],ms(v)] for k,v in live.items()])
p('Đo đến lần requestAnimationFrame có hai ảnh BEV đã giải mã từ thời điểm dự kiến xử lý. Ước lượng dựa trên đồng hồ hệ thống cùng máy. Mẫu chỉ gồm frame quan sát được, có thể bỏ frame. Hai lượt thay đổi cả checkpoint và tải nền nên không thể tách riêng tác động của giao thức. Đây là phát lại dữ liệu, chưa kiểm chứng cảm biến trực tiếp.')
p()
p('## 5. Full Fusion FP32 và CenterPoint')
fp={}
warm_times={}
for k in ['occupancy','fast-fp32']:
    path=g/k/'benchmark_report.json'
    if not path.exists(): continue
    v=read(path)
    if v['successful_frame_count']!=79: continue
    assert v['reference_check']['passed']
    if k=='occupancy':
        for file in ['manifest.json','timings.csv']:
            assert (g/k/file).read_bytes().startswith((new_run/'before-resume'/file).read_bytes())
    rows=[r for r in occupancy_forwards(g/k,v) if r['warmup']=='False']
    warm_times[k]={r['sample_token']:float(r['forward_s']) for r in rows}
    sessions=[select(s,'id','predictions_new','predictions_cached','wall_s') for s in v['sessions']]
    fp[k]=dict(metrics=metrics(v['metrics']),sessions=sessions,warm_count=len(rows),
        wall_s=sum(s['wall_s'] for s in sessions),peak_mib=v['allocator']['peak_allocated_bytes']/2**20,
        timing_s={q:dict(zip(('median','p95'),np.percentile([float(r[q]) for r in rows],[50,95]).tolist())) for q in ('preprocessing_s','forward_s','frame_wall_s')})
data['fp32']=fp
table(['Full FP32','IoU %','mIoU %','Prep s p50/p95','Forward s','Toàn frame s','Đỉnh MiB','Toàn lượt s'],[[k+' '+period,*short(x['metrics']),*[ms(y) for y in x['timing_s'].values()],f'{x["peak_mib"]:.1f}',f'{x["wall_s"]:.1f}'] for k in ['occupancy','fast-fp32'] for period,src in [('trước',old['fp32']),('sau',fp)] if (x:=src.get(k))])
if len(fp)==2:
    common=sorted(set.intersection(*(set(x) for x in warm_times.values())))
    paired={k:float(np.median([times[t] for t in common])) for k,times in warm_times.items()}
    data['matched_forward_s']=dict(count=len(common),median=paired)
    data['forward_speedup']=paired['occupancy']/paired['fast-fp32']
    table(['Phiên FP32','Dự đoán mới','Đọc cache','Thời gian s'],[
        [k+' · '+str(i),s['predictions_new'],s['predictions_cached'],round(s['wall_s'],2)]
        for k,x in fp.items() for i,s in enumerate(x['sessions'],1)])
    p(f"Loại lần suy luận đầu mỗi tiến trình còn {fp['occupancy']['warm_count']} mẫu gốc và {fp['fast-fp32']['warm_count']} mẫu tối ưu. Trên {len(common)} token chung, trung vị forward giảm từ {paired['occupancy']:.3f} xuống {paired['fast-fp32']:.3f} giây, nhanh hơn {data['forward_speedup']:.2f} lần. Tổng thời gian cộng các phiên có cả kiểm tra cache, loại thời gian gián đoạn. Đỉnh cấp phát PyTorch qua WSL vượt 4 GiB VRAM vật lý, không thể coi toàn bộ dung lượng đó nằm trên GPU.")
    p('Full Fusion có 79 frame dùng được, hai frame đầu không đủ radar trước thời điểm LiDAR. Trạng thái partial chỉ được chấp nhận sau kiểm tra đúng hai token và đối chiếu EvalMetric. Hai mạng cùng dùng 79 frame khi so sánh chất lượng trên tập con.')
else:
    p('Full Fusion gốc chưa hoàn tất. Các hàng trước là số liệu lịch sử.')
matched=read(new_run/'repeat/stream.json')['metrics']['matched']
table(['Cùng 79 frame','IoU %','mIoU %'],[['Lightweight sau',*short(matched)]]+[[k,*short(x['metrics'])] for k,x in fp.items()])
det=read(g/'detection/benchmark_report.json')
assert det['successful_frames']==81
data['detection']=dict(metrics=det['metrics'],latency=det['latency_all_invocations']['excluding_marked_warmup'])
d0=old['detection']['after']
table(['CenterPoint · 81 frame','Trước','Sau'],[[k+' %',rate(d0['metrics'][k]),rate(det['metrics'][k])] for k in ('mAP','NDS')]+[[k.removesuffix('_s')+' ms',round(d0['latency'][k]*1000,2),round(data['detection']['latency'][k]*1000,2)] for k in ('median_s','p95_s')])
table(['AP %','Trước','Sau'],[[k,rate(d0['metrics']['per_class_ap'][k]),rate(x)] for k,x in det['metrics']['per_class_ap'].items()])
p('## 6. Stress test fusion')
data['stress']=read(g/'stress/robustness_report.json')['results']
prior={(x['config'],x['scenario']):x['after'] for x in old['stress']}
table(['Cấu hình','Kịch bản','mIoU % trước','Sau','IoU % sau','p50 ms trước','Sau'],[[x['config'],x['scenario'],y['miou_pct'],x['miou_pct'],x['iou_pct'],y['median_latency_ms'],x['median_latency_ms']] for x in data['stress'] for y in [prior[x['config'],x['scenario']]]])
p('CR gồm camera và radar. CL gồm camera và LiDAR. CLR dùng cả ba. Bốn frame cho mỗi điều kiện. Thời gian ensemble chỉ tính ghép kết quả đã có. Trọng số theo kịch bản đã biết và thời tiết mô phỏng.')
p()
p('## 7. Video, LiDAR và Temporal')
data['videos']={n:read(b/n/'video.json') for n in ['video-online','video-offline','replay-10hz']}
table(['Clip 32 frame','Cặp đạt /31','p50/p95 ms trước','Sau','Toàn lượt trước s','Sau s'],[[k,v['verified_pairs'],ms(w['decode_and_kernel_ms']),ms(v['decode_and_kernel_ms']),round(w['elapsed_s'],3),round(v['elapsed_s'],3)] for k,v in data['videos'].items() for w in [old['video'][k]]])
p('Clip MJPEG từ CAM_FRONT được đánh giá độc lập. Tọa độ mặt đất từ camera có hiệu chuẩn chỉ áp dụng trên mặt phẳng z=0. Dữ liệu đơn mắt chưa cung cấp chiều sâu thực của từng vật thể.')
data['preview']=read(lab/'preview/preview.json')
table(['LiDAR BEV','IoU %','Quan sát %','Gồm I/O p50 / p95 ms'],[[k,rate(x['binary_bev_obstacle_iou']),rate(x['observed_fraction']),ms(x['with_io_ms'])] for k,x in [('Trước',old['preview']['after']),('Sau',data['preview'])]])
data['temporal']={k:select(read(g/(k+'.json')),'window_count','warm_median_ms','warm_p95_ms') for k in ['temporal-cpu','temporal']}
table(['Forward Temporal','Cửa sổ','p50 ms','p95 ms'],[[k,v['window_count'],round(v['warm_median_ms'],2),round(v['warm_p95_ms'],2)] for k,v in [('GPU trước',old['temporal']['after']),*data['temporal'].items()]])
p('## 8. Kiểm thử và bằng chứng')
files=[Path('work')/x/'summary.json' for x in ['next-e2e-cyqjc6uu','next-e2e-rnvaiab6','next-e2e-eaz_2gsj'] if (Path('work')/x/'summary.json').exists()]
qa_log=new_run/'live3.log'
qa_dir=Path(textlog(qa_log).splitlines()[0])
if (qa_dir/'summary.json').is_file():
    files.append(qa_dir/'summary.json')
browser=browser_reports(files)
qa=Path('work')/browser['urban']['evidence']
match=re.search(r'Live cadence (\{.*\})',textlog(qa/'playwright.log'))
if match:
    sample=json.loads(match[1])
    interval=np.diff(sample['shown'])
    assert len(interval)==100 and np.all(np.diff(sample['sequence'])==1)
    assert abs(interval.sum()-10000)<100 and max(interval)<200
    data['cadence']=dict(**sample,hz=1000/np.mean(interval),p95_interval_ms=float(np.percentile(interval,95)),
                         p95_latency_ms=float(np.percentile(sample['delays'],95)))
    p('### Kiểm tra nhịp hiển thị Next.js')
    table(['Phép đo','Khung hình','Nhịp quan sát Hz','Độ trễ p50 / p95 ms'],[
        ['Trước · 5 giây',35,'7,00',ms(live['Chờ frame mới'])],
        ['Sau · 100 khoảng',101,round(1000/np.mean(interval),3),
        ' / '.join(f'{v:.2f}' for v in np.percentile(sample['delays'],[50,95]))]])
    p(f'Chromium ghi nhận 101 số thứ tự liên tiếp qua ranh giới hai chu kỳ phát. Khoảng cách p50, p95 và tối đa lần lượt là {np.median(interval):.2f}, {np.percentile(interval,95):.2f} và {max(interval):.2f} ms. Mỗi mẫu cần cả hai ảnh đã giải mã. Cửa sổ đo trước và sau khác nhau. Bộ đệm 240 ms làm tăng độ trễ hiển thị. Không suy rộng nhịp phát này sang cảm biến trực tiếp hay phiên chạy dài.')
    logs=textlog(qa/'replay.log').splitlines()
    info=[json.loads(v) for v in logs if v.startswith('{')]
    data['worker']=info
    table(['Chu kỳ worker','p95 ms','Bỏ gói','Trễ hạn'],[
        [s['cycle'],round(s['p95'],2),s['skipped'],s['missed']] for s in info if 'cycle' in s])
    p('Chu kỳ worker và cửa sổ đo trên trình duyệt không trùng hoàn toàn.')
    p()
    p('Lượt đầu bỏ 8 gói trong chu kỳ đầu khi giải mã trong vòng lặp. Sau khi giải mã trước, worker không bỏ gói trong chu kỳ đầu nhưng trình duyệt mất một frame. Phiên bản sau cùng dùng hàng đợi ngắn và tách việc gia hạn phiên khỏi luồng lấy ảnh. GPU suy luận lại từng khung từ lưới riêng đã nạp vào RAM. Thời gian nạp và dựng lưới riêng cho phát lại là '+str(round(info[0]['preload_s'],2))+' giây. Phép đo GPU ở mục 4 vẫn bao gồm giải mã từng gói.')
data['browser']=browser
table(['Nhóm Next.js','Playwright','Chromium riêng','Bằng chứng trong work/'],[[k,x['playwright'],int(not x['playwright']),x['evidence']] for k,x in browser.items()])
tests=[Path('work/test-suite-rSh89r/unit.xml'),Path('work/test-suite-rSh89r/synthetic.xml'),Path('work/test-suite-aOk8ku/mini.xml'),Path('work/test-suite-3YPib0/web.xml'),b/'urban.xml',new_run/'gpu-final.xml',new_run/'upgrade.xml']
if (b/'streams.log').exists():
    stream=Path(textlog(b/'streams.log').splitlines()[0].split('Output: ')[1])
    tests.append(stream/'stream-eval.xml')
    rows=[]
    data['streaming']={}
    for k in ['stream','stream-paced','stream4d']:
        sr=read(stream/k/'stream.json')
        data['streaming'][k]=dict(timing=sr['timing_ms'],schedule=sr.get('schedule'),metrics=metrics(sr['metrics']['all']))
        hist=old['streams'][k]
        rows.append([k,*short(hist['metrics']['all']),*short(sr['metrics']['all']),ms(hist['timing_ms']['total_ms']),ms(sr['timing_ms']['total_ms']),sr.get('schedule',{}).get('missed','—')])
    table(['Streaming','IoU trước %','mIoU trước %','IoU sau %','mIoU sau %','p50/p95 trước ms','p50/p95 sau ms','Trễ /81'],rows)
    if (stream/'stream-eval.xml').exists():
        data['fp16']={k:read(stream/k/'online_benchmark_report.json')['warm_median_forward_ms'] for k in ['online-reference','online','online-exact']}
        table(['FP16 · 6 frame','Forward ấm trước ms','Sau ms'],[[k,round(old['online'][k]['warm_median_forward_ms'],2),round(v,2)] for k,v in data['fp16'].items()])
tests.append(new_run/'ledger.xml')
data['tests']={q.stem:suite(q) for q in tests}
table(['Nhóm','Đạt','JUnit s','Bằng chứng trong work/'],[[k,v['passed'],round(v['seconds'],1),v['evidence']] for k,v in data['tests'].items()])
data['totals']=dict(pytest=sum(t['passed'] for t in data['tests'].values()),playwright=sum(t['playwright'] for t in browser.values()),chromium=sum(not t['playwright'] for t in browser.values()))
p(f"Tổng cộng {data['totals']['pytest']} ca pytest, {data['totals']['playwright']} ca Playwright và {data['totals']['chromium']} luồng Chromium riêng.")
p('Các nhóm QA chạy trên các bản build theo thứ tự sửa lỗi. Báo cáo lấy kết quả mới nhất của mỗi nhóm. Kiểm tra độc lập API Urban Lab gồm 8 ca, không cộng lặp vào bộ web. Audit kiểm tra hash từng artifact và yêu cầu 79 dự đoán mới trên 79 token riêng biệt qua các phiên. Mọi lần đọc cache phải khớp với dự đoán trước đó và không được ghi nhận thời gian forward.')
p()
p('Bằng chứng chính nằm trong work/lab-next2, work/lab-next1, work/test-suite-a6cATk và work/urban-lab-tqlAlS. [Hướng dẫn tái tạo](URBAN_ADAS_LAB.md).')
out.with_suffix('.md').write_text('\n'.join(lines)+'\n')
out.with_suffix('.json').write_text(json.dumps(data,indent=2,allow_nan=False,ensure_ascii=False))
print('tests',sum(x['passed'] for x in data['tests'].values()),'browser',sum(x['playwright'] or 1 for x in browser.values()))
