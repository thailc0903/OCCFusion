"""Collect the 17 December paired replay and grouped holdout evidence from the repo root."""
import json
import re
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from .paired_eval import compare


def read(path):
    return json.loads(path.read_bytes())


def browser(log, passed=True):
    run = Path(log.read_text().splitlines()[0])
    group = read(run/'summary.json')['groups']['urban']
    assert group['passed'] == passed and (not passed or group['restart'])
    qa = Path(group['directory'])
    match = re.search(r'Live cadence (\{.*\})',(qa/'playwright.log').read_text())
    data = json.loads(match[1])
    worker = [json.loads(s) for s in (qa/'replay.log').read_text().splitlines() if s.startswith('{')]
    assert len(data['shown']) == len(data['delays']) == len(data['sequence'])
    assert np.all(np.diff(data['sequence']) == 1)
    return dict(data, worker=worker, passed=passed, evidence=str(qa.relative_to(Path.cwd())))


def cadence(data):
    delta = np.diff(data['shown'])
    return dict(n=len(delta)+1,hz=1000/np.mean(delta),interval_ms=np.percentile(delta,[50,95,100]).tolist(),
                latency_ms=np.percentile(data['delays'],[50,95,100]).tolist(),
                late=sum(d>=100 for d in data['delays']))


def generate(root):
    paired = compare([root/name for name in ('before','focus','mirror','hist','history_only','repeat')])
    runs = paired['runs']
    assert runs[3]['checkpoint'] == runs[0]['checkpoint'] == runs[-1]['checkpoint']
    assert np.array_equal(*(np.load(root/k/'stream-labels.npy',mmap_mode='r') for k in ('hist','repeat')))
    cv = read(root/'cv/replay.json')
    folds = read(root/'cv/scores.json')
    tokens = [r['token'] for f in folds['folds'] for r in f['test']]
    assert len(tokens)==len(set(tokens))==323 and len(cv['by_scene'])==8
    prior = read(Path('docs/EVAL_FUSION_2026-12-16.json'))
    browser_data = [prior['cadence'],browser(root/'live.log'),browser(root/'first-long.log'),
                    browser(root/'loaded.log',False),browser(root/'long.log')]
    display = [cadence(v) for v in browser_data]
    assert display[-1]['n']==301 and display[-1]['latency_ms'][2]<100
    config = browser_data[-1]['worker'][0]
    assert config['history']==2 and config['mirror'] and config['predecode']
    tests = {}
    for name in ['unit','api']:
        suite = ElementTree.parse(root/(name+'.xml')).find('testsuite')
        assert not any(int(suite.get(k)) for k in ('errors','failures','skipped'))
        tests[name] = int(suite.get('tests'))
    matched = [read(root/k/'stream.json')['metrics']['matched'] for k in ('before','hist')]
    full = read(Path('work/test-suite-a6cATk/occupancy/benchmark_report.json'))['metrics']
    lines = ['# Urban ADAS Lab · 17/12/2026','',
             'RTX 3050 Laptop 4 GiB, WSL, nuScenes mini. Chỉ dùng cho phân tích có kỹ sư kiểm duyệt. [Dữ liệu và bằng chứng](EVAL_REPLAY_2026-12-17.json).','']
    def table(header, rows):
        lines.extend(['| '+' | '.join(header)+' |','|'+'---|'*len(header)])
        lines.extend('| '+' | '.join(map(str,r))+' |' for r in rows)
        lines.append('')
    def pct(x):
        return f'{100*x:.3f}'
    lines.extend(['## 1. Hai cảnh validation, 81 frame và 26 cửa sổ dự báo','',
        'A dùng rot.pt cũ. B tinh chỉnh 48 epoch với Dice 1,6 và 40% cơ hội chọn vùng có vật thể nếu có. Phản chiếu đảo vận tốc ngang rồi gộp logit theo tọa độ gốc. Lịch sử dùng tối đa hai lượt quét LiDAR trước, cách mốc hiện tại tối đa 150 ms và bù chuyển động xe. Không bù riêng chuyển động từng vật thể.',''])
    names = ['A gốc','B lấy thêm vùng vật thể','B + phản chiếu','A + lịch sử + phản chiếu','A + lịch sử','A + lịch sử + phản chiếu lặp lại']
    table(['Cấu hình','IoU %','mIoU %','EPE m/s','ADE m','FDE m','p95 ms','Trễ /81'],
          [[name,pct(r['occupancy_iou']),pct(r['semantic_miou']),*[f"{r['flow'][k]:.4f}" for k in
           ('pooled_dynamic_epe_mps','ADE_m','FDE_m')],round(r['response_ms_p95'],2),r['missed']] for name,r in zip(names,runs)])
    lines.extend(['Đo từ lịch phát gói đã nạp vào RAM, gồm giải mã, dựng lưới, suy luận và dự báo ba mốc. Hai lần chạy cấu hình A + lịch sử + phản chiếu cho nhãn giống hệt nhau. Cùng hai cảnh được dùng để so nhiều cấu hình nên đây là kết quả thăm dò.',''])
    table(['Cùng 79 frame đủ radar','IoU %','mIoU %'],[[k,pct(m['occupancy_iou']),pct(m['semantic_miou'])] for k,m in zip(
           ['Lightweight trước','Lightweight sau','Full Fusion gốc từ lượt trước'],matched+[full])])
    gap = [100*(full['semantic_miou']-m['semantic_miou']) for m in matched]
    lines.extend([f"Khoảng cách mIoU với Full Fusion giảm từ {gap[0]:.3f} xuống {gap[1]:.3f} điểm phần trăm. Bản mới cải thiện ADE và FDE nhưng EPE động tăng nhẹ. Cần xem lại người đi bộ và mặt đường trước khi sử dụng kết quả ở bước khác.",''])
    table(['IoU lớp %','Trước','Sau','Δ điểm %'],[[k,pct(x),pct(runs[3]['class_iou'][k]),pct(runs[3]['class_iou'][k]-x)] for k,x in runs[0]['class_iou'].items()])
    table(['Dự báo','mIoU +0,5 s %','+1 s %','+1,5 s %','ADE động m','FDE động m'],
          [[names[i],*map(pct,runs[i]['future_miou']),round(runs[i]['flow']['moving_ADE_m'],4),round(runs[i]['flow']['moving_FDE_m'],4)] for i in (0,3)])
    lines.extend(['## 2. Đánh giá chéo trên tám cảnh bổ sung','',
        'Chia tám cảnh mini_train thành hai nhóm xen kẽ theo tên. Mỗi lần huấn luyện từ đầu 32 epoch trên bốn cảnh, không dùng teacher hay checkpoint đã xem cảnh kiểm tra. Mỗi frame được chấm ngoài nhóm huấn luyện đúng một lần cho từng cấu hình. Cột lịch sử và phản chiếu dùng cùng trọng số với cột một lượt quét trong từng nhóm. Dòng gộp cộng ma trận nhầm lẫn rồi tính mIoU trên 16 lớp. Đây là kiểm tra phương pháp, không phải 323 mẫu mới cho rot.pt.',''])
    table(['Cảnh','Số frame','Một lượt %','Lịch sử %','Lịch sử + phản chiếu %','Lấy thêm vùng vật thể %'],
          [[scene,sum(1 for f in folds['folds'] for r in f['test'] if scene in ('Gộp',r['scene'])),
            *[pct(v[k]['semantic_miou']) for k in ('single','history','mirror_history')],
            pct((folds['pooled']['focus'] if scene=='Gộp' else next(f['models']['focus']['by_scene'][scene] for f in folds['folds'] if scene in f['models']['focus']['by_scene']))['semantic_miou'])]
           for scene,v in [*sorted(cv['by_scene'].items()),('Gộp',cv['pooled'])]])
    lines.extend(['Lịch sử và phản chiếu cải thiện 6/8 cảnh so với một lượt quét. Hai cảnh giảm là scene-0553 và scene-1100. Dữ liệu vẫn nằm trong nuScenes mini, chưa có bộ thu thập độc lập ngoài miền.','',
        '## 3. Chromium và Next.js','',
        'Tính từ lịch cấp frame đến lần requestAnimationFrame quan sát đủ hai ảnh đã giải mã, dùng đồng hồ cùng máy. Chưa đo thời điểm pixel vật lý xuất hiện. Chuỗi số thứ tự phải liên tục, tần số tính từ các khoảng thực tế.',''])
    table(['Phiên','Frame','Hz','Khoảng p95 ms','Trễ p50 ms','p95 ms','Max ms','≥100 ms'],
          [[k,v['n'],round(v['hz'],3),round(v['interval_ms'][1],2),*[round(x,2) for x in v['latency_ms']],v['late']]
           for k,v in zip(['Trước, đệm 240 ms','Giao diện mới, A','A + lịch sử + phản chiếu, trước sửa khởi động','NDJSON, chạy cùng đợt build (không đạt)','NDJSON, chạy riêng (đạt)'],display)])
    lines.extend(['Lượt NDJSON chạy riêng đạt ngưỡng trên toàn bộ 301 frame trong khoảng 30 giây. Hai frame 98 và 99 vượt 100 ms trong lượt chạy cùng đợt build. Kiểm tra này không chứng minh cam kết thời gian thực cứng. Chưa tách riêng được ảnh hưởng của tải nền và dao động lịch thực thi.',''])
    lines.extend(['Lượt 301 frame đầu tiên chạy liên tục có một mẫu đầu 103,23 ms. API sau đó chờ ảnh ngay khi worker khởi động. Playwright quan sát từ trước ảnh đầu thay vì đợi hoàn thành phép kiểm tra hiển thị có thời gian chờ riêng. Điều kiện đạt cuối yêu cầu cả 301 mẫu đều dưới 100 ms.',''])
    lines.extend(['Lượt kế tiếp có đủ 301 ảnh nhưng một mẫu ở số thứ tự 211 mất 105,04 ms, p95 73,04 ms (work/urban-qa-8g9ydlqv). Giao diện cuối cập nhật trực tiếp hai ảnh PNG cùng lúc với decoding=sync, bỏ hai ảnh tạm ngoài màn hình. Trình duyệt kiểm tra kích thước tự nhiên, trạng thái tải và vùng hiển thị của cả hai ảnh trước khi ghi nhận.',''])
    lines.extend(['Chỉ thay cách dựng ảnh vẫn có bước nhảy số thứ tự và độ trễ tối đa 104,41 ms (work/urban-qa-mhlps4pf). Phiên bản cuối truyền nhiều cặp ảnh trên một kết nối NDJSON, tắt nén và xác thực lại sau mỗi kết nối khoảng bốn giây.',''])
    lines.extend([f"Khởi tạo lưới và nạp đầu vào mất {config['preload_s']:.2f} s, dùng thêm {config['staged_mib']:.1f} MiB GPU cho đầu vào. Đo sau khởi động. Nguồn 2 Hz phát lại ở 10 Hz. Không lưu trước dự đoán. Chỉ tính mốc +1,5 s cho ảnh tương lai. Không suy rộng ra cảm biến trực tiếp hay tải dài hạn.",''])
    table(['Chu kỳ worker','p95 ms','Bỏ gói','Trễ hạn'],[[s['cycle'],round(s['p95'],2),s['skipped'],s['missed']] for s in browser_data[-1]['worker'] if 'p95' in s])
    lines.extend(['Lượt dài đầu tiên chỉ quan sát được 234/301 frame do worker khởi động lại sau 66 frame. Log ở work/urban-qa-86eek_zz. Sau sửa, worker kiểm tra thời hạn phiên bằng đồng hồ đơn điệu giữa hai lần gia hạn. Bảng trên dùng lượt kiểm thử lại.',''])
    lines.extend(['Lượt tiếp theo có đủ 301 frame nhưng độ trễ âm khi đồng hồ hệ thống nhảy lùi khoảng 1,8 giây (work/urban-qa-qg2szqb5). Loại toàn bộ lượt này. Worker hiện đo từ lịch cấp gói bằng đồng hồ đơn điệu, quy đổi sang giờ hệ thống ngay trước khi xuất mỗi cặp ảnh. Phép đo vẫn có thể sai nếu đồng hồ thay đổi trong lúc truyền ảnh. E2E từ chối giá trị âm.',''])
    lines.extend([f"Đạt {tests['unit']} kiểm thử mô hình và streaming, {tests['api']} API. Các lượt E2E đạt trong bảng đã kiểm tra khởi động lại. [Báo cáo đầy đủ của vòng trước](EVAL_FUSION_2026-12-16.md).",''])
    path = Path('docs/EVAL_REPLAY_2026-12-17')
    path.with_suffix('.md').write_text('\n'.join(lines))
    path.with_suffix('.json').write_text(json.dumps(dict(paired=paired,matched=matched,full_reference=full,
        cv=cv,folds=folds,display=display,browser=browser_data,tests=tests),allow_nan=False,indent=2))


if __name__ == '__main__':
    generate(Path('work/lab-next3'))
