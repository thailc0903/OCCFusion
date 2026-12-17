# Urban ADAS Lab · 17/12/2026

RTX 3050 Laptop 4 GiB, WSL, nuScenes mini. Chỉ dùng cho phân tích có kỹ sư kiểm duyệt. [Dữ liệu và bằng chứng](EVAL_REPLAY_2026-12-17.json).

## 1. Hai cảnh validation, 81 frame và 26 cửa sổ dự báo

A dùng rot.pt cũ. B tinh chỉnh 48 epoch với Dice 1,6 và 40% cơ hội chọn vùng có vật thể nếu có. Phản chiếu đảo vận tốc ngang rồi gộp logit theo tọa độ gốc. Lịch sử dùng tối đa hai lượt quét LiDAR trước, cách mốc hiện tại tối đa 150 ms và bù chuyển động xe. Không bù riêng chuyển động từng vật thể.

| Cấu hình | IoU % | mIoU % | EPE m/s | ADE m | FDE m | p95 ms | Trễ /81 |
|---|---|---|---|---|---|---|---|
| A gốc | 35.003 | 10.127 | 0.5348 | 0.5229 | 0.7727 | 71.74 | 0 |
| B lấy thêm vùng vật thể | 34.224 | 10.029 | 0.5427 | 0.5266 | 0.7797 | 70.14 | 0 |
| B + phản chiếu | 34.310 | 10.322 | 0.5497 | 0.5182 | 0.7627 | 67.59 | 0 |
| A + lịch sử + phản chiếu | 35.587 | 10.575 | 0.5356 | 0.5116 | 0.7544 | 76.85 | 0 |
| A + lịch sử | 35.396 | 10.410 | 0.5303 | 0.5214 | 0.7707 | 69.44 | 0 |
| A + lịch sử + phản chiếu lặp lại | 35.587 | 10.575 | 0.5356 | 0.5116 | 0.7544 | 73.05 | 0 |

Đo từ lịch phát gói đã nạp vào RAM, gồm giải mã, dựng lưới, suy luận và dự báo ba mốc. Hai lần chạy cấu hình A + lịch sử + phản chiếu cho nhãn giống hệt nhau. Cùng hai cảnh được dùng để so nhiều cấu hình nên đây là kết quả thăm dò.

| Cùng 79 frame đủ radar | IoU % | mIoU % |
|---|---|---|
| Lightweight trước | 35.104 | 10.200 |
| Lightweight sau | 35.693 | 10.654 |
| Full Fusion gốc từ lượt trước | 44.179 | 23.068 |

Khoảng cách mIoU với Full Fusion giảm từ 12.868 xuống 12.414 điểm phần trăm. Bản mới cải thiện ADE và FDE nhưng EPE động tăng nhẹ. Cần xem lại người đi bộ và mặt đường trước khi sử dụng kết quả ở bước khác.

| IoU lớp % | Trước | Sau | Δ điểm % |
|---|---|---|---|
| barrier | 0.000 | 0.000 | 0.000 |
| bicycle | 0.000 | 0.000 | 0.000 |
| bus | 12.674 | 17.004 | 4.331 |
| car | 24.073 | 25.269 | 1.196 |
| construction_vehicle | 0.000 | 0.000 | 0.000 |
| motorcycle | 0.000 | 0.000 | 0.000 |
| pedestrian | 11.927 | 10.828 | -1.099 |
| traffic_cone | 0.000 | 0.000 | 0.000 |
| trailer | 0.000 | 0.000 | 0.000 |
| truck | 8.766 | 8.821 | 0.055 |
| driveable_surface | 25.572 | 24.963 | -0.609 |
| other_flat | 0.077 | 0.000 | -0.077 |
| sidewalk | 12.050 | 13.141 | 1.091 |
| terrain | 9.856 | 10.381 | 0.526 |
| manmade | 22.701 | 23.621 | 0.921 |
| vegetation | 34.342 | 35.167 | 0.826 |

| Dự báo | mIoU +0,5 s % | +1 s % | +1,5 s % | ADE động m | FDE động m |
|---|---|---|---|---|---|
| A gốc | 9.470 | 9.103 | 8.912 | 1.9452 | 2.9061 |
| A + lịch sử + phản chiếu | 9.814 | 9.371 | 9.118 | 1.871 | 2.7834 |

## 2. Đánh giá chéo trên tám cảnh bổ sung

Chia tám cảnh mini_train thành hai nhóm xen kẽ theo tên. Mỗi lần huấn luyện từ đầu 32 epoch trên bốn cảnh, không dùng teacher hay checkpoint đã xem cảnh kiểm tra. Mỗi frame được chấm ngoài nhóm huấn luyện đúng một lần cho từng cấu hình. Cột lịch sử và phản chiếu dùng cùng trọng số với cột một lượt quét trong từng nhóm. Dòng gộp cộng ma trận nhầm lẫn rồi tính mIoU trên 16 lớp. Đây là kiểm tra phương pháp, không phải 323 mẫu mới cho rot.pt.

| Cảnh | Số frame | Một lượt % | Lịch sử % | Lịch sử + phản chiếu % | Lấy thêm vùng vật thể % |
|---|---|---|---|---|---|
| scene-0061 | 39 | 5.154 | 5.550 | 5.516 | 5.282 |
| scene-0553 | 41 | 6.166 | 5.993 | 5.974 | 5.380 |
| scene-0655 | 41 | 5.551 | 5.967 | 5.958 | 5.873 |
| scene-0757 | 41 | 4.544 | 4.606 | 4.720 | 4.622 |
| scene-0796 | 40 | 5.559 | 5.957 | 5.977 | 5.625 |
| scene-1077 | 41 | 6.423 | 7.179 | 7.193 | 6.897 |
| scene-1094 | 40 | 4.958 | 5.124 | 5.169 | 5.676 |
| scene-1100 | 40 | 7.920 | 7.830 | 7.850 | 7.187 |
| Gộp | 323 | 6.423 | 6.590 | 6.622 | 6.275 |

Lịch sử và phản chiếu cải thiện 6/8 cảnh so với một lượt quét. Hai cảnh giảm là scene-0553 và scene-1100. Dữ liệu vẫn nằm trong nuScenes mini, chưa có bộ thu thập độc lập ngoài miền.

## 3. Chromium và Next.js

Tính từ lịch cấp frame đến lần requestAnimationFrame quan sát đủ hai ảnh đã giải mã, dùng đồng hồ cùng máy. Chưa đo thời điểm pixel vật lý xuất hiện. Chuỗi số thứ tự phải liên tục, tần số tính từ các khoảng thực tế.

| Phiên | Frame | Hz | Khoảng p95 ms | Trễ p50 ms | p95 ms | Max ms | ≥100 ms |
|---|---|---|---|---|---|---|---|
| Trước, đệm 240 ms | 101 | 10.067 | 100.81 | 270.37 | 271.37 | 337.37 | 101 |
| Giao diện mới, A | 101 | 10.02 | 117.1 | 41.5 | 58.5 | 77.5 | 0 |
| A + lịch sử + phản chiếu, trước sửa khởi động | 301 | 10.012 | 100.6 | 67.23 | 67.23 | 103.23 | 1 |
| NDJSON, chạy cùng đợt build (không đạt) | 301 | 9.995 | 115.6 | 53.69 | 55.69 | 103.69 | 2 |
| NDJSON, chạy riêng (đạt) | 301 | 9.99 | 100.5 | 60.02 | 62.02 | 68.02 | 0 |

Lượt NDJSON chạy riêng đạt ngưỡng trên toàn bộ 301 frame trong khoảng 30 giây. Hai frame 98 và 99 vượt 100 ms trong lượt chạy cùng đợt build. Kiểm tra này không chứng minh cam kết thời gian thực cứng. Chưa tách riêng được ảnh hưởng của tải nền và dao động lịch thực thi.

Lượt 301 frame đầu tiên chạy liên tục có một mẫu đầu 103,23 ms. API sau đó chờ ảnh ngay khi worker khởi động. Playwright quan sát từ trước ảnh đầu thay vì đợi hoàn thành phép kiểm tra hiển thị có thời gian chờ riêng. Điều kiện đạt cuối yêu cầu cả 301 mẫu đều dưới 100 ms.

Lượt kế tiếp có đủ 301 ảnh nhưng một mẫu ở số thứ tự 211 mất 105,04 ms, p95 73,04 ms (work/urban-qa-8g9ydlqv). Giao diện cuối cập nhật trực tiếp hai ảnh PNG cùng lúc với decoding=sync, bỏ hai ảnh tạm ngoài màn hình. Trình duyệt kiểm tra kích thước tự nhiên, trạng thái tải và vùng hiển thị của cả hai ảnh trước khi ghi nhận.

Chỉ thay cách dựng ảnh vẫn có bước nhảy số thứ tự và độ trễ tối đa 104,41 ms (work/urban-qa-mhlps4pf). Phiên bản cuối truyền nhiều cặp ảnh trên một kết nối NDJSON, tắt nén và xác thực lại sau mỗi kết nối khoảng bốn giây.

Khởi tạo lưới và nạp đầu vào mất 5.84 s, dùng thêm 148.3 MiB GPU cho đầu vào. Đo sau khởi động. Nguồn 2 Hz phát lại ở 10 Hz. Không lưu trước dự đoán. Chỉ tính mốc +1,5 s cho ảnh tương lai. Không suy rộng ra cảm biến trực tiếp hay tải dài hạn.

| Chu kỳ worker | p95 ms | Bỏ gói | Trễ hạn |
|---|---|---|---|
| 0 | 50.31 | 0 | 0 |
| 1 | 50.84 | 0 | 0 |
| 2 | 51.6 | 0 | 0 |
| 3 | 51.14 | 0 | 0 |

Lượt dài đầu tiên chỉ quan sát được 234/301 frame do worker khởi động lại sau 66 frame. Log ở work/urban-qa-86eek_zz. Sau sửa, worker kiểm tra thời hạn phiên bằng đồng hồ đơn điệu giữa hai lần gia hạn. Bảng trên dùng lượt kiểm thử lại.

Lượt tiếp theo có đủ 301 frame nhưng độ trễ âm khi đồng hồ hệ thống nhảy lùi khoảng 1,8 giây (work/urban-qa-qg2szqb5). Loại toàn bộ lượt này. Worker hiện đo từ lịch cấp gói bằng đồng hồ đơn điệu, quy đổi sang giờ hệ thống ngay trước khi xuất mỗi cặp ảnh. Phép đo vẫn có thể sai nếu đồng hồ thay đổi trong lúc truyền ảnh. E2E từ chối giá trị âm.

Đạt 124 kiểm thử mô hình và streaming, 8 API. Các lượt E2E đạt trong bảng đã kiểm tra khởi động lại. [Báo cáo đầy đủ của vòng trước](EVAL_FUSION_2026-12-16.md).
