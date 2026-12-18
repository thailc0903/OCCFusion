# Kiểm chứng Pipeline Hợp Nhất v3 · 17/12/2026

## Phạm vi

WSL trên máy phát triển, GPU 4 GiB. Chỉ phân tích. Dữ liệu thật dùng cho mô phỏng UAV xuất phát từ một mẫu nuScenes mini. Cảnh tĩnh và ảnh tô màu theo đám mây điểm không thể đại diện cho chuyển động của các đối tượng khi bay thật. Chưa có GT đồng bộ trên không. Không suy ra mIoU UAV, tỷ lệ bỏ sót hay xác suất va chạm từ các số dưới đây.

## A và B · Tải và độ trễ

UDP và WebSocket từng nhận 10/10 tick trên loopback khi bật geometry, mất gói mô phỏng 5%, seed 12. P95 xử lý lần lượt 37,48 và 44,87 ms. Thiếu radar một lần ở mỗi lượt. Đây là kiểm tra hai tiến trình gửi và nhận có giải mã thực.

Replay CUDA với 301 tick, 10 Hz và mất gói 5%. Đơn vị ms. P95 của từng công đoạn được tính riêng. Xử lý bắt đầu sau đồng bộ và kết thúc trước ghi live.json. Phản hồi tính từ lịch phát tới khi ghi xong, bao gồm thời gian xếp hàng. Chưa gồm trình duyệt. Nạp sẵn chỉ chuẩn bị dữ liệu thô, chưa chạy model. Cột trễ chỉ tính trên khung xử lý được.

| Cấu hình | Xử lý/tick | Seed p95 | Suy luận và dự báo p95 | Xử lý p95 | Phản hồi p95 | Max | Trễ ≥100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ban đầu, tạo gói trong vòng phát | 299/301 | 7,85 | 75,32 | 115,76 | 2135,67 | 2475,35 | 181 |
| Giữ voxel trên GPU, preload 2,11 s, mirror | 299/301 | 7,02 | 52,71 | 93,13 | 277,36 | 283,44 | 116 |
| Giữ voxel trên GPU, preload 2,01 s, single-pass | 299/301 | 8,47 | 54,82 | 99,13 | 506,50 | 532,04 | 191 |

Hai thay đổi cùng lúc và điều kiện tải nền khác nhau nên chưa tách được hiệu quả riêng. Single-pass tắt suy luận ảnh lật, cần đánh giá lại độ chính xác. Khi không đủ dữ liệu trong cửa sổ nhân quả, hệ thống bỏ tick. Số lần vượt 100 ms và số tick bỏ qua được báo riêng. Không chứng nhận hiển thị 10 Hz dưới 100 ms.

Dữ liệu tại work/drone-gpu.log, work/drone-preload.log, work/drone-fast.log, work/drone-udp/summary.json và work/drone-ws/summary.json.

## B · So sánh thời tiết trên xe

Hai khung f03 của scene-0103 và scene-0916, 6 kịch bản, 3 checkpoint, 36 lần suy luận. Điểm mIoU tính theo %, chênh lệch theo điểm phần trăm. Tính cùng dự đoán cho cả hai phương pháp trộn. Bảng cũ biết trước tên kịch bản, v3 chỉ dùng tín hiệu. Đây là kiểm tra phát triển với mẫu nhỏ và có dùng scene-0103 để điều chỉnh thuật toán.

| Kịch bản | CR | CL | CLR | Bảng cũ | V3 | Δ |
|---|---:|---:|---:|---:|---:|---:|
| Sạch | 18,97 | 21,72 | 21,03 | 23,03 | 21,58 | −1,45 |
| Mưa 2 | 14,64 | 15,10 | 15,90 | 17,21 | 16,05 | −1,16 |
| Mưa 3 | 4,44 | 5,04 | 7,37 | 6,51 | 5,10 | −1,41 |
| Sương mù | 17,76 | 16,66 | 17,72 | 20,29 | 17,82 | −2,47 |
| Mất camera trước | 16,11 | 19,12 | 17,53 | 19,72 | 18,09 | −1,63 |
| Lệch 2° | 16,95 | 20,19 | 19,64 | 21,13 | 19,99 | −1,14 |

**Chưa đạt mục tiêu 6/6.** Tại mưa 3, bộ đo vệt sáng ưu tiên CL quá mạnh dù CLR có mIoU cao hơn. Tại cảnh sạch, trọng số CR rất thấp ở nhiều vị trí không có radar, làm giảm đa dạng dự đoán. Cần hiệu chuẩn trên các cảnh train riêng, đo trên tập độc lập trước khi thay cấu hình Urban ADAS. Benchmark báo cả frozen_miou_pct và miou_pct. Độ trễ ensemble chỉ đo phần trộn CPU. Dữ liệu tại work/drone-stress-v3/robustness_report.json.

## C · Video

16 khung CAM_FRONT scene-0103, 2 Hz, giả định camera cao 1,6 m. 8/15 cặp có PnP đạt điều kiện, 7 cặp giữ nguyên pose. Đã tạo occupancy.npz, gaussians_3d.json, flow_4d.npz, summary.json tại work/video-v3. Chưa đánh giá sai số quỹ đạo và chiều sâu bằng GT.

## D · Kiểm chứng

Tại lần kiểm tra nền cuối của lượt mirror nạp sẵn, 1.329/1.332 ô dự báo vật cản có bằng chứng. Tập xác nhận nằm trong tập dự báo. 61/68 cột bị khuất trong dấu chân giả định có thêm quan sát từ trên cao. Một ô được quan sát có thể là ô trống. Không diễn giải 89,71% này thành tỷ lệ giảm tai nạn. Dữ liệu kiểm tra UQ tổng hợp chỉ để thử luồng tính toán. Không dùng bảng đó trong demo chính.

## E · Kiểm thử và duyệt

73 ca Python cho Drone, offline và stress, 15 ca backend cho Drone và Urban đã qua. Có hai cảnh báo phụ thuộc. Xem work/drone-tests.log và work/drone-backend.log.

Playwright qua 1/1, 0 flaky và 0 skipped. Build production và TypeScript đạt. Trình duyệt thấy số khung thay đổi và giải mã được ảnh 200 px. Sau khi cập nhật luồng, bản lưu vẫn giữ khung cũ. Reviewer không được xem live hoặc bản riêng trước khi gửi. Phê duyệt tồn tại qua lần khởi động lại. Dữ liệu tại work/drone-qa-2cj7prn2/playwright.log và work/drone-live-e2e.log. E2E dùng bản sao khung mô phỏng trong vùng QA riêng, không đo tốc độ vẽ liên tục.
