# Student v6 và ba vòng tiếp theo · 17/12/2026

[Bảng v1–v6 gốc](../work/lab-next11/eval-v96d4h/comparison.md) · [So sánh từng lớp và từng lần đo trình duyệt](../work/lab-next12/eval-rBa7Ce/comparison.md) · [Đối chiếu từng nhóm cảnh báo](../work/lab-next12/eval-rBa7Ce/audit.json) · [Thử nghiệm chuyển động offline](../work/lab-next12/eval-rBa7Ce/offline_v8.json)

## Phạm vi và kết luận

Đo trên RTX 3050 Laptop. 184 frame thuộc 23 cảnh Trainval Part 1 có đủ dữ liệu trong 1.203 frame đã chọn. Mỗi lượt mới chạy lại v6 làm đối chứng và kiểm tra ma trận nhầm lẫn trùng khớp. Mini có 81 frame và 26 cửa sổ dự báo. Không dùng số liệu này để suy luận hiệu năng toàn bộ trainval. Các cảnh đã được dùng nhiều lần để thiết kế thuật toán.

V6 cải thiện mIoU từ 13,5539% ở v5 lên 13,5639%. Số FP voxel người đi bộ giảm 4.491 nhưng TP giảm 349, recall giảm 0,7796 điểm %. Bicycle mất 0,0051 điểm IoU, motorcycle tăng 0,0009 và pedestrian tăng 0,1114. V6 Weighted giữ 27 FN thay vì 28 ở v6 thường. Hai cấu hình có cùng nhãn semantic.

V7 kết hợp các hàng phân loại người đi bộ của v4 với đầu ra hai bánh v5 sau khi xác nhận cùng backbone và dữ liệu huấn luyện. V8 điều chỉnh điểm người đi bộ theo độ cao của các điểm LiDAR và mật độ lân cận. Cả hai là thí nghiệm suy luận, không có epoch huấn luyện mới. V8 tăng 0,0117 điểm mIoU so với v6. Khoảng bootstrap 95% cho mức tăng là 0,00335 đến 0,02053 điểm, chỉ mang tính thăm dò. Số FP người đi bộ giảm 4.395 nhưng TP giảm 276. Recall 21,7705% chưa đạt mốc 24,4622% của VRU. Bicycle 1,3445% vẫn thấp hơn 1,3585% của v5.

## Vận tốc và cảnh báo

Thử mở rộng sang 8 ô lân cận cùng lớp và độ cao, chỉ bổ sung vận tốc khi có ít nhất hai ô chuyển động nhất quán và thiếu radar tại chỗ. Với radar thích ứng, ADE/FDE giảm nhưng phát sinh một FN mới. Loại phương án đó. V9 dùng trọng số Gaussian cùng 8 ô, không giữ hai quy tắc ghi đè của radar thích ứng. Chạy lại luồng GPU và đối chiếu byte của 81 lưới semantic v8/v9. Trainval không đo lại cho v9 vì checkpoint và nhánh semantic trùng v8.

| Phiên bản | EPE m/s | ADE m | FDE m | FP/FN ưu tiên dịch ngang |
|---|---:|---:|---:|---:|
| v2 Weighted | 0,528412 | 0,498632 | 0,742449 | 15/27 |
| v5 Weighted | 0,532413 | 0,501145 | 0,741035 | 17/27 |
| v6 Weighted | 0,532084 | 0,500548 | 0,740293 | 15/27 |
| v7 | 0,532101 | 0,500472 | 0,740199 | 15/27 |
| v8 | 0,532113 | 0,500419 | 0,740114 | 15/27 |
| v9 | 0,530071 | 0,489647 | 0,728955 | 15/27 |

V9 giảm EPE khoảng 0,38%, ADE 2,18% và FDE 1,53% so với v6 Weighted. EPE còn cao hơn v2 Weighted khoảng 0,00166 m/s. Trên 312 tình huống dịch ngang, v9 có 179 TP, 15 FP, 27 FN, 91 TN sau lọc. Trước lọc có 17 FP và 27 FN. Không phát sinh FN so với v6 Weighted. Hai FP giảm nhờ lọc tán cây trên cùng một frame, ở hai mốc thời gian. Trên 78 tình huống gốc có 6 FP, 72 TN và không có ca dương để tính recall. Tầng ưu tiên chạy offline cho kỹ sư review.

## Đo hiển thị

Playwright quan sát 301 frame, tải nền khoảng một lõi CPU, phát lại dữ liệu nạp sẵn. Tái sử dụng bản build Next.js của v6 sau khi đối chiếu thư mục nguồn. Ngưỡng cận trên độ trễ dưới 100 ms áp dụng cho mọi frame, kể cả frame đầu. Không bỏ các lần thất bại khi tổng hợp.

- V6 thường đạt 9,995 Hz và max 82,522 ms. V6 Weighted có hai frame vượt ngưỡng, sequence 40 và 87. GPU không báo trễ.
- V7 lần đầu lỗi CSRF trước khi đo, lần chạy lại max 101,079 ms. Không thay đổi cơ chế xác thực.
- V8 lần đầu max 109,791 ms. Sau khi mở luồng sớm, max 116,677 ms và dòng cuối log tải CPU bị ngắt. Sau khi dùng bộ đệm đầu ra CUDA ghim trong RAM, Playwright và kiểm tra khởi động lại đạt, max 98,318 ms. Việc sửa script khi chạy gây lỗi shell cuối lượt. Báo cáo tự động giữ trạng thái thất bại của cả lượt. Đã kiểm tra lại cú pháp script.

- V9 lần đầu có 4 frame ≥100 ms, max 114,357 ms. Log cho thấy thời gian hệ thống WSL lùi trong khi GPU vẫn phát. API đã chuyển sang đồng hồ đơn điệu để kiểm tra độ mới và dùng thứ tự lịch sử khi tìm frame kế tiếp. Không thay cách đo Playwright. Lần chạy lại đạt 301 frame ở 9,989 Hz, p95 75,062 ms và max 92,462 ms. Không mất chuỗi, khoảng cách hiển thị lớn nhất 118,2 ms. Playwright và kiểm tra restart đạt. Log tải có ba bước lùi đồng hồ, nên tỷ lệ thời gian CPU trên thời gian hệ thống chỉ xấp xỉ.

Các lượt chạy không chứng minh giới hạn độ trễ dài hạn. Không thay checkpoint mặc định, không điều khiển xe.

## Tái tạo

Trong WSL tại thư mục dự án, chạy lần lượt `bash tools/run_student_trials.sh bench`, `bash tools/run_student_trials.sh flow v9`, `bash tools/run_student_trials.sh loaded v9` và `"$HOME/.venvs/rav25/bin/python" -m tools.urban_lab.trial_report`. Lệnh bench tạo thư mục mới và cập nhật latest. Bản báo cáo này liên kết cố định tới eval-rBa7Ce.
