# Student v1 và v2 · nuScenes · 17/12/2026

Nguồn là [bảng so sánh 16 lớp](../work/lab-next7/eval-NfSpRm/comparison.md) và [kết quả kiểm tra](../work/lab-next7/eval-NfSpRm/checks.json). Chạy lại báo cáo bằng `bash tools/run_student_v2.sh report` khi con trỏ latest vẫn ở eval-NfSpRm.

**Giữ v1 làm mốc.** Cả ba cấu hình đều còn tiêu chí chưa đạt. Chưa phê duyệt sử dụng hạ nguồn.

## Occupancy trên 184 frame Trainval Part 1

Occupancy IoU nhích từ 36,8412% lên 36,8498% nhưng semantic mIoU giảm từ 13,5667% xuống 12,9690%. Chỉ construction_vehicle và traffic_cone tăng. Hai cấu hình v2 cho cùng nhãn trên mini. Part 1 đánh giá một lần cho mỗi checkpoint.

| Lớp | TP tăng | FP tăng | Precision v1 → v2 | Recall v1 → v2 |
|---|---:|---:|---:|---:|
| bicycle | 25 | 3.237 | 4,90 → 2,22% | 1,79 → 2,31% |
| motorcycle | 9 | 4.590 | 1,35 → 0,55% | 2,68 → 3,57% |
| pedestrian | 6.167 | 193.010 | 16,77 → 6,16% | 21,53 → 35,31% |

V2 tăng số dự đoán dương nhanh hơn số dự đoán đúng. Lấy mẫu tập trung vào VRU và cập nhật toàn mạng có thể góp phần gây ra hiện tượng này. Chưa có thí nghiệm tách riêng từng nguyên nhân. Các frame đã được dùng phân tích lỗi nên cần kiểm chứng độc lập.

## Mini và cảnh báo offline

Trên 26 cửa sổ, EPE gộp giảm từ 0,53277 xuống 0,52867 rồi 0,52841 m/s với weighted. EPE nhóm đang chuyển động tốt nhất ở v2 thường (3,00176 so với 3,00563 m/s của weighted). FDE của weighted đạt 0,74245 m so với 0,74423 m của v1.

Trên hành lang gốc, cả ba có 6 FP và 0 FN. Trên hành lang dịch ngang, weighted tăng FP thô từ 17 lên 18. Ở mức ưu tiên, FP giảm 17 → 15 và FN giảm 28 → 27 nhưng có hai FN mới tại +7 m ở 1,0 s và 1,5 s. Cả hai đều được phát hiện ở mức thô. Xem token trong báo cáo chi tiết. Không dùng chỉ tiêu gộp để bỏ qua hai lỗi này.

## Replay Next.js với tải xấp xỉ một lõi CPU

Mỗi lượt quan sát 301 frame sau preload. Dùng cận trên độ trễ từ đồng hồ đơn điệu, khoảng bất định rộng 20,2–20,9 ms. V1 có hai frame vượt ngân sách theo cận trên, v2 có một và một lần đứt chuỗi. Weighted đạt 9,995 Hz, p95 90,393 ms, max 91,093 ms và không đứt chuỗi. Khoảng cách lớn nhất giữa hai frame là 132,4 ms. Một lần đạt chưa chứng minh độ ổn định dài hạn hay độ trễ cảm biến trực tiếp.

## Thí nghiệm v3 chưa đo

Khởi tạo từ v1, chỉ cập nhật các hàng đầu ra VRU, cố định BatchNorm và đặc trưng. Tính radar cùng lúc với CUDA trong worker replay. Khi phân tích offline, giữ thêm các cột mỏng ở cạnh vật cản có bằng chứng. So sánh trên cùng tập bằng `bash tools/run_student_v3.sh bench` rồi `bash tools/run_student_v3.sh loaded`. Cả ba lượt dùng chung worker mới. So sánh thời gian với lần chạy cũ chịu ảnh hưởng của tải hệ thống.
