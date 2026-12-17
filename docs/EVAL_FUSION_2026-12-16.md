# Urban ADAS Lab · cập nhật 17/12/2026

Đối chiếu trên RTX 3050 Laptop 4 GiB qua WSL. Dữ liệu nuScenes mini gồm scene-0103 và scene-0916. Tất cả kết quả dành cho phân tích bản ghi, cần kỹ sư xem lại. Không dùng để điều khiển xe.

Mốc Lightweight trước là Dice. Mốc Full Fusion trước lấy từ [báo cáo 16/12](EVAL_URBAN_2026-12-16.md). [Dữ liệu đối chiếu](EVAL_FUSION_2026-12-16.json) lưu kết quả và mã kiểm tra.

**Kết luận** · mIoU tăng từ 9,43% lên 10,13%. EPE giảm từ 0,5553 xuống 0,5348 m/s. Hai lượt cuối cho cùng nhãn trên 81 frame. Cần thêm cảnh độc lập để kiểm tra khả năng khái quát.

## 1. Lightweight và chuyển giao từ OCCFusion

Huấn luyện 323 frame mini_train. Từ checkpoint 96 epoch, tinh chỉnh 48 epoch với nhãn cứng OCCFusion đã kiểm tra SHA-256 trên 186 frame. Chỉ dùng voxel có độ tin cậy ít nhất 0,75 và nhãn trùng GT hoặc GT chưa biết. Bổ sung lật trục khi tăng cường dữ liệu. Huấn luyện tiếp 48 epoch có Dice loss trung bình theo lớp. Không dùng đầu vào tương lai khi suy luận. Đây là đối chiếu thăm dò vì nhiều cấu hình cùng được xem trên hai cảnh validation.

| Cấu hình | IoU % | mIoU % | EPE m/s | ADE m | FDE m | ADE động m | FDE động m | p95 ms | Trễ /81 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Gốc 96 epoch | 34.464 | 8.362 | 0.5353 | 0.5398 | 0.7988 | 2.0270 | 3.0281 | 74.38 | 0 |
| Dice trước | 34.840 | 9.427 | 0.5553 | 0.5317 | 0.7847 | 2.0079 | 2.9948 | 69.88 | 0 |
| Dice + radar đồng thuận | 34.840 | 9.427 | 0.5368 | 0.5244 | 0.7757 | 1.9620 | 2.9406 | 62.78 | 0 |
| Hoán đổi trục +0,60 | 34.970 | 10.141 | 0.5406 | 0.5237 | 0.7740 | 1.9471 | 2.9102 | 84.28 | 3 |
| Thêm lấp khe | 34.970 | 10.142 | 0.5406 | 0.5237 | 0.7740 | 1.9471 | 2.9103 | 70.87 | 0 |
| Lấp khe +0,25 | 34.892 | 9.975 | 0.5377 | 0.5243 | 0.7744 | 1.9500 | 2.9125 | 51.57 | 0 |
| Hoán đổi trục +0,45 | 34.998 | 10.083 | 0.5395 | 0.5235 | 0.7736 | 1.9462 | 2.9082 | 52.89 | 0 |
| Bản chọn | 35.003 | 10.127 | 0.5348 | 0.5229 | 0.7727 | 1.9452 | 2.9061 | 48.55 | 0 |
| Bản chọn chạy lại | 35.003 | 10.127 | 0.5348 | 0.5229 | 0.7727 | 1.9452 | 2.9061 | 49.39 | 0 |

IoU và mIoU tính từ ma trận nhầm lẫn gộp 81 frame. Đã kiểm tra lại nhãn, token, tuổi cảm biến và danh sách cửa sổ dự báo. Độ trễ phụ thuộc tải máy. Các lượt chạy khác thời điểm và có thể trùng tải QA.

Huấn luyện thêm 48 epoch với hoán đổi hai trục của BEV, nhãn, vận tốc và bản đồ teacher. Trọng số Dice 1,3. Khi thiếu điểm radar trong vùng 7 × 7, chỉ bổ sung từ vùng 11 × 11 có ít nhất hai điểm và tỷ lệ năng lượng của vận tốc trung bình so với trung bình năng lượng đạt 0,8. Bản chọn dịch logit trống +0,60 và logit động +0,35 trước khi lấy argmax. Bản lấp khe đạt mIoU nhỉnh hơn nhưng EPE và FDE cao hơn. Các thay đổi cùng lúc không cho phép tách riêng đóng góp của từng thành phần.

| Lớp | IoU Dice trước % | IoU sau % | Δ điểm % |
| --- | --- | --- | --- |
| barrier | 0.000 | 0.000 | +0.000 |
| bicycle | 0.000 | 0.000 | +0.000 |
| bus | 9.551 | 12.674 | +3.122 |
| car | 23.325 | 24.073 | +0.748 |
| construction_vehicle | 0.000 | 0.000 | +0.000 |
| motorcycle | 0.035 | 0.000 | -0.035 |
| pedestrian | 10.763 | 11.927 | +1.164 |
| traffic_cone | 0.000 | 0.000 | +0.000 |
| trailer | 0.000 | 0.000 | +0.000 |
| truck | 5.795 | 8.766 | +2.971 |
| driveable_surface | 25.531 | 25.572 | +0.042 |
| other_flat | 0.059 | 0.077 | +0.018 |
| sidewalk | 12.421 | 12.050 | -0.371 |
| terrain | 9.072 | 9.856 | +0.783 |
| manmade | 21.645 | 22.701 | +1.056 |
| vegetation | 32.637 | 34.342 | +1.704 |

Các lớp barrier, construction_vehicle và trailer không có voxel GT trên 81 frame này. IoU 0 khi có dự đoán dương giả không cho biết khả năng tìm đối tượng thật thuộc các lớp đó.

## 2. Dự báo trên 26 cửa sổ

| Nhánh | mIoU +0,5 s % | +1 s % | +1,5 s % | EPE m/s | ADE m | FDE m | ADE động m | FDE động m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| kinematic trước | 21.110 | 20.119 | 19.502 | 0.4292 | 0.5165 | 0.7752 | 1.7350 | 2.6304 |
| kinematic sau | 21.110 | 20.119 | 19.502 | 0.4292 | 0.5165 | 0.7752 | 1.7350 | 2.6304 |
| temporal trước | 21.134 | 20.318 | 19.759 | 0.4619 | 0.5286 | 0.7861 | 1.7152 | 2.5916 |
| temporal sau | 21.134 | 20.318 | 19.759 | 0.4619 | 0.5286 | 0.7861 | 1.7152 | 2.5916 |
| hybrid trước | 21.134 | 20.318 | 19.759 | 0.4531 | 0.5168 | 0.7755 | 1.7197 | 2.6059 |
| hybrid sau | 21.134 | 20.318 | 19.759 | 0.4531 | 0.5168 | 0.7755 | 1.7197 | 2.6059 |
| Lightweight Dice trước | 8.534 | 8.294 | 8.177 | 0.5553 | 0.5317 | 0.7847 | 2.0079 | 2.9948 |
| Lightweight sau | 9.470 | 9.103 | 8.912 | 0.5348 | 0.5229 | 0.7727 | 1.9452 | 2.9061 |

Có 1.262 lượt quỹ đạo gồm 254 di chuyển và 1.008 đứng yên. Các cửa sổ chồng lấn nên không thể xem là các cảnh độc lập. ADE là sai số trung bình qua ba mốc và FDE là sai số tại mốc cuối. Trường flow và occupancy dự báo được cố định trước khi đọc GT tương lai.

| Nhóm | ADE trước m | ADE sau m | FDE trước m | FDE sau m |
| --- | --- | --- | --- | --- |
| Chuyển động | 2.0079 | 1.9452 | 2.9948 | 2.9061 |
| Đứng yên | 0.1598 | 0.1645 | 0.2278 | 0.2351 |


| Lab từ cache · ms | GPU trước p50 / p95 | GPU sau | CPU sau |
| --- | --- | --- | --- |
| model_ms | 217.40 / 329.38 | 221.54 / 344.57 | 1945.79 / 2154.15 |
| gate_ms | 15.18 / 18.00 | 15.01 / 18.45 | 16.73 / 24.38 |
| cached_forecast_ms | 1356.24 / 1572.48 | 1339.50 / 1547.97 | 3400.34 / 3797.75 |
| checks_with_sensor_io_ms | 274.23 / 304.07 | 277.60 / 306.40 | 303.10 / 480.94 |

## 3. Cảnh báo và độ bất định

| Hành lang | Mức | TP | FP | FN | TN | Precision % | Recall % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Gốc | Mọi giao | 0 | 33 | 0 | 45 | 0.000 | — |
| Gốc | Ưu tiên cũ | 0 | 5 | 0 | 73 | 0.000 | — |
| Gốc | Thận trọng | 0 | 27 | 0 | 51 | 0.000 | — |
| Dịch ngang | Mọi giao | 197 | 54 | 9 | 52 | 78.486 | 95.631 |
| Dịch ngang | Ưu tiên cũ | 179 | 26 | 27 | 80 | 87.317 | 86.893 |
| Dịch ngang | Thận trọng | 197 | 47 | 9 | 59 | 80.738 | 95.631 |

Bộ lọc thận trọng hạ mức các ô cô lập thiếu hỗ trợ, giữ bằng chứng LiDAR, bề mặt thẳng đứng và các lớp dễ tổn thương. Giữ nguyên cảnh báo gốc để đối chiếu. Mốc so sánh không tăng bỏ sót là mọi giao, không phải mức ưu tiên cũ. Hành lang gốc không có dương thật. Hành lang dịch ngang ±3,5 và ±7 m là giả định. Chưa có cơ sở khẳng định tính an toàn ngoài mẫu.

| Coverage % | Trước | Sau |
| --- | --- | --- |
| empirical_coverage_overall | 94.283 | 94.283 |
| empirical_coverage_dynamic | 95.739 | 95.739 |
| empirical_coverage_geo_occupied | 90.205 | 90.205 |


| Hiệu chuẩn | Chưa hiệu chuẩn | Sau hiệu chuẩn |
| --- | --- | --- |
| ece | 0.049229 | 0.020111 |
| brier_top1 | 0.053412 | 0.045691 |
| nll_top1 | 0.254711 | 0.160905 |

Xác suất còn lại ngoài top-1 được chia đều. Mức danh nghĩa 95% vẫn chưa đạt ở tất cả các nhóm. Physics Guard, phép kiểm tra camera và khai thác ca khó nằm ngoài vòng phát nhanh. Không gọi VLM ngoài máy.

## 4. Thời gian xử lý và Next.js

| Lightweight · ms | Trước p50 / p95 | Sau p50 / p95 |
| --- | --- | --- |
| prep_ms | 20.78 / 33.60 | 17.96 / 21.34 |
| gpu_with_copy_ms | 7.78 / 36.72 | 5.53 / 20.08 |
| total_ms | 44.00 / 69.01 | 31.90 / 47.75 |
| forecast_ms | 8.60 / 14.89 | 8.25 / 10.28 |
| Phản hồi | 45.42 / 69.88 | 34.00 / 49.39 |

Phát lại ở 10 Hz từ gói mã hóa trong RAM. Nguồn nuScenes thật lấy mẫu 2 Hz. Phản hồi tính từ lịch nhận gói đến khi có nhãn và ba dự báo trên CPU. Không gồm ghi tệp, GT, web và khởi tạo. Các phân vị xử lý loại frame đầu, phản hồi giữ đủ 81 frame.

| Thời gian ngoài vòng lặp | Trước s | Sau s |
| --- | --- | --- |
| Khởi tạo | 2.117 | 1.625 |
| Nạp dữ liệu | 4.635 | 3.231 |


| Chromium · đo 5 giây | Frame phân biệt | p50 / p95 ms |
| --- | --- | --- |
| Thăm dò 100 ms | 50 | 124.35 / 150.51 |
| Chờ frame mới | 35 | 66.79 / 93.84 |

Đo đến lần requestAnimationFrame có hai ảnh BEV đã giải mã từ thời điểm dự kiến xử lý. Ước lượng dựa trên đồng hồ hệ thống cùng máy. Mẫu chỉ gồm frame quan sát được, có thể bỏ frame. Hai lượt thay đổi cả checkpoint và tải nền nên không thể tách riêng tác động của giao thức. Đây là phát lại dữ liệu, chưa kiểm chứng cảm biến trực tiếp.

## 5. Full Fusion FP32 và CenterPoint

| Full FP32 | IoU % | mIoU % | Prep s p50/p95 | Forward s | Toàn frame s | Đỉnh MiB | Toàn lượt s |
| --- | --- | --- | --- | --- | --- | --- | --- |
| occupancy trước | 44.179 | 23.068 | 2.68 / 4.75 | 45.99 / 59.82 | 50.89 / 70.83 | 5455.8 | 4017.1 |
| occupancy sau | 44.179 | 23.068 | 3.02 / 3.62 | 39.26 / 45.36 | 46.99 / 51.16 | 5455.8 | 3599.1 |
| fast-fp32 trước | 44.179 | 23.068 | 0.59 / 0.79 | 3.35 / 12.82 | 6.00 / 15.66 | 2529.7 | 686.6 |
| fast-fp32 sau | 44.179 | 23.067 | 0.55 / 0.84 | 3.35 / 12.46 | 6.05 / 15.18 | 2529.7 | 691.0 |


| Phiên FP32 | Dự đoán mới | Đọc cache | Thời gian s |
| --- | --- | --- | --- |
| occupancy · 1 | 46 | 0 | 1949.45 |
| occupancy · 2 | 33 | 46 | 1649.66 |
| fast-fp32 · 1 | 79 | 0 | 690.97 |

Loại lần suy luận đầu mỗi tiến trình còn 77 mẫu gốc và 78 mẫu tối ưu. Trên 77 token chung, trung vị forward giảm từ 39.257 xuống 3.355 giây, nhanh hơn 11.70 lần. Tổng thời gian cộng các phiên có cả kiểm tra cache, loại thời gian gián đoạn. Đỉnh cấp phát PyTorch qua WSL vượt 4 GiB VRAM vật lý, không thể coi toàn bộ dung lượng đó nằm trên GPU.
Full Fusion có 79 frame dùng được, hai frame đầu không đủ radar trước thời điểm LiDAR. Trạng thái partial chỉ được chấp nhận sau kiểm tra đúng hai token và đối chiếu EvalMetric. Hai mạng cùng dùng 79 frame khi so sánh chất lượng trên tập con.

| Cùng 79 frame | IoU % | mIoU % |
| --- | --- | --- |
| Lightweight sau | 35.104 | 10.200 |
| occupancy | 44.179 | 23.068 |
| fast-fp32 | 44.179 | 23.067 |


| CenterPoint · 81 frame | Trước | Sau |
| --- | --- | --- |
| mAP % | 41.280 | 41.280 |
| NDS % | 47.759 | 47.759 |
| median ms | 64.02 | 69.73 |
| p95 ms | 79.94 | 102.76 |


| AP % | Trước | Sau |
| --- | --- | --- |
| car | 87.486 | 87.486 |
| truck | 67.420 | 67.420 |
| bus | 97.694 | 97.694 |
| trailer | 0.000 | 0.000 |
| construction_vehicle | 0.000 | 0.000 |
| pedestrian | 87.257 | 87.257 |
| motorcycle | 49.041 | 49.041 |
| bicycle | 23.884 | 23.884 |
| traffic_cone | 0.019 | 0.019 |
| barrier | 0.000 | 0.000 |

## 6. Stress test fusion

| Cấu hình | Kịch bản | mIoU % trước | Sau | IoU % sau | p50 ms trước | Sau |
| --- | --- | --- | --- | --- | --- | --- |
| CR | clean | 18.37 | 18.37 | 35.1 | 3101.5 | 3276.5 |
| CR | rain_s2 | 15.17 | 15.17 | 31.32 | 3130.9 | 3295.9 |
| CR | rain_s3 | 5.61 | 5.61 | 24.3 | 3057.1 | 3235.8 |
| CR | fog_s2 | 17.82 | 17.82 | 34.57 | 3057.4 | 3088.0 |
| CR | cam_front_drop | 16.5 | 16.5 | 30.56 | 3489.3 | 3644.8 |
| CR | extrinsic_drift_2deg | 17.03 | 17.03 | 34.64 | 3100.3 | 3389.4 |
| CL | clean | 21.96 | 21.96 | 44.84 | 3176.6 | 3249.2 |
| CL | rain_s2 | 15.83 | 15.83 | 36.14 | 5205.6 | 3296.7 |
| CL | rain_s3 | 6.95 | 6.95 | 32.11 | 3259.0 | 3554.7 |
| CL | fog_s2 | 18.69 | 18.69 | 37.02 | 3295.7 | 3397.1 |
| CL | cam_front_drop | 20.19 | 20.19 | 43.37 | 3938.5 | 4212.7 |
| CL | extrinsic_drift_2deg | 20.79 | 20.79 | 44.7 | 3291.8 | 3471.4 |
| CLR | clean | 22.79 | 22.79 | 45.69 | 3204.1 | 3293.4 |
| CLR | rain_s2 | 17.58 | 17.58 | 37.55 | 3358.7 | 3589.1 |
| CLR | rain_s3 | 9.1 | 9.09 | 32.82 | 7431.1 | 3543.5 |
| CLR | fog_s2 | 19.22 | 19.22 | 38.34 | 7347.8 | 3745.4 |
| CLR | cam_front_drop | 20.74 | 20.74 | 44.53 | 3325.4 | 3438.3 |
| CLR | extrinsic_drift_2deg | 21.45 | 21.45 | 45.65 | 3291.5 | 3438.7 |
| ADAPTIVE_ENSEMBLE | clean | 23.9 | 23.9 | 45.76 | 210.4 | 256.6 |
| ADAPTIVE_ENSEMBLE | rain_s2 | 18.24 | 18.25 | 38.75 | 209.2 | 224.3 |
| ADAPTIVE_ENSEMBLE | rain_s3 | 7.61 | 7.61 | 30.45 | 198.2 | 208.8 |
| ADAPTIVE_ENSEMBLE | fog_s2 | 21.3 | 21.3 | 40.7 | 202.9 | 206.4 |
| ADAPTIVE_ENSEMBLE | cam_front_drop | 21.93 | 21.93 | 43.93 | 202.5 | 264.5 |
| ADAPTIVE_ENSEMBLE | extrinsic_drift_2deg | 22.4 | 22.39 | 45.28 | 206.1 | 205.7 |

CR gồm camera và radar. CL gồm camera và LiDAR. CLR dùng cả ba. Bốn frame cho mỗi điều kiện. Thời gian ensemble chỉ tính ghép kết quả đã có. Trọng số theo kịch bản đã biết và thời tiết mô phỏng.

## 7. Video, LiDAR và Temporal

| Clip 32 frame | Cặp đạt /31 | p50/p95 ms trước | Sau | Toàn lượt trước s | Sau s |
| --- | --- | --- | --- | --- | --- |
| video-online | 23 | 10.59 / 13.63 | 11.31 / 16.20 | 0.365 | 0.424 |
| video-offline | 23 | 10.97 / 15.41 | 10.73 / 17.49 | 1.48 | 1.571 |
| replay-10hz | 23 | 11.00 / 13.28 | 11.04 / 13.36 | 3.203 | 3.203 |

Clip MJPEG từ CAM_FRONT được đánh giá độc lập. Tọa độ mặt đất từ camera có hiệu chuẩn chỉ áp dụng trên mặt phẳng z=0. Dữ liệu đơn mắt chưa cung cấp chiều sâu thực của từng vật thể.

| LiDAR BEV | IoU % | Quan sát % | Gồm I/O p50 / p95 ms |
| --- | --- | --- | --- |
| Trước | 16.965 | 11.764 | 9.21 / 11.58 |
| Sau | 16.965 | 11.764 | 7.03 / 8.59 |


| Forward Temporal | Cửa sổ | p50 ms | p95 ms |
| --- | --- | --- | --- |
| GPU trước | 26 | 83.09 | 208.12 |
| temporal-cpu | 26 | 2066.48 | 3687.5 |
| temporal | 26 | 214.04 | 335.51 |

## 8. Kiểm thử và bằng chứng
### Kiểm tra nhịp hiển thị Next.js

| Phép đo | Khung hình | Nhịp quan sát Hz | Độ trễ p50 / p95 ms |
| --- | --- | --- | --- |
| Trước · 5 giây | 35 | 7,00 | 66.79 / 93.84 |
| Sau · 100 khoảng | 101 | 10.067 | 270.37 / 271.37 |

Chromium ghi nhận 101 số thứ tự liên tiếp qua ranh giới hai chu kỳ phát. Khoảng cách p50, p95 và tối đa lần lượt là 100.00, 100.81 và 102.00 ms. Mỗi mẫu cần cả hai ảnh đã giải mã. Cửa sổ đo trước và sau khác nhau. Bộ đệm 240 ms làm tăng độ trễ hiển thị. Không suy rộng nhịp phát này sang cảm biến trực tiếp hay phiên chạy dài.

| Chu kỳ worker | p95 ms | Bỏ gói | Trễ hạn |
| --- | --- | --- | --- |
| 0 | 67.81 | 0 | 0 |
| 1 | 88.39 | 0 | 2 |

Chu kỳ worker và cửa sổ đo trên trình duyệt không trùng hoàn toàn.

Lượt đầu bỏ 8 gói trong chu kỳ đầu khi giải mã trong vòng lặp. Sau khi giải mã trước, worker không bỏ gói trong chu kỳ đầu nhưng trình duyệt mất một frame. Phiên bản sau cùng dùng hàng đợi ngắn và tách việc gia hạn phiên khỏi luồng lấy ảnh. GPU suy luận lại từng khung từ lưới riêng đã nạp vào RAM. Thời gian nạp và dựng lưới riêng cho phát lại là 13.71 giây. Phép đo GPU ở mục 4 vẫn bao gồm giải mã từng gói.

| Nhóm Next.js | Playwright | Chromium riêng | Bằng chứng trong work/ |
| --- | --- | --- | --- |
| review | 18 | 0 | review-qa-367sawrj |
| jobs | 4 | 0 | jobs-qa-e0q785ml |
| benchmark | 4 | 0 | benchmark-qa-96s1zvi4 |
| csrf | 0 | 1 | csrf-qa-1ulrqh5s |
| detection | 0 | 1 | detection-qa-c0skkevq |
| cameras | 0 | 1 | cameras-qa-ubp4r_a6 |
| detection-benchmark | 0 | 1 | detection-benchmark-qa-ao7p02z1 |
| urban | 1 | 0 | urban-qa-fo3naxaj |
| smoke | 1 | 0 | job-smoke-sbpxk1f0 |
| detection-smoke | 0 | 1 | detection-smoke-qa-sjgoo1kb |


| Streaming | IoU trước % | mIoU trước % | IoU sau % | mIoU sau % | p50/p95 trước ms | p50/p95 sau ms | Trễ /81 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| stream | 33.936 | 7.830 | 33.936 | 7.830 | 165.59 / 196.78 | 89.18 / 118.38 | — |
| stream-paced | 33.934 | 7.828 | 33.934 | 7.828 | 53.27 / 66.63 | 34.24 / 63.76 | 0 |
| stream4d | 34.464 | 8.362 | 34.464 | 8.362 | 66.17 / 70.57 | 65.67 / 68.84 | 0 |


| FP16 · 6 frame | Forward ấm trước ms | Sau ms |
| --- | --- | --- |
| online-reference | 2375.1 | 2379.2 |
| online | 2045.1 | 2028.8 |
| online-exact | 2552.9 | 2511.7 |


| Nhóm | Đạt | JUnit s | Bằng chứng trong work/ |
| --- | --- | --- | --- |
| unit | 618 | 68.3 | test-suite-rSh89r/unit.xml |
| synthetic | 179 | 3.3 | test-suite-rSh89r/synthetic.xml |
| mini | 880 | 339.6 | test-suite-aOk8ku/mini.xml |
| web | 209 | 1292.4 | test-suite-3YPib0/web.xml |
| urban | 119 | 3.0 | lab-next1/urban.xml |
| gpu-final | 203 | 16.8 | lab-next2/gpu-final.xml |
| upgrade | 13 | 7.0 | lab-next2/upgrade.xml |
| stream-eval | 91 | 8.2 | stream-eval-yAMInw/stream-eval.xml |
| ledger | 9 | 0.4 | lab-next2/ledger.xml |

Tổng cộng 2321 ca pytest, 28 ca Playwright và 5 luồng Chromium riêng.
Các nhóm QA chạy trên các bản build theo thứ tự sửa lỗi. Báo cáo lấy kết quả mới nhất của mỗi nhóm. Kiểm tra độc lập API Urban Lab gồm 8 ca, không cộng lặp vào bộ web. Audit kiểm tra hash từng artifact và yêu cầu 79 dự đoán mới trên 79 token riêng biệt qua các phiên. Mọi lần đọc cache phải khớp với dự đoán trước đó và không được ghi nhận thời gian forward.

Bằng chứng chính nằm trong work/lab-next2, work/lab-next1, work/test-suite-a6cATk và work/urban-lab-tqlAlS. [Hướng dẫn tái tạo](URBAN_ADAS_LAB.md).
