# Student v12 so với v11e

**Giữ v12d cho nghiên cứu.** Tăng IoU cả ba lớp ưu tiên trên Part 1, có đánh đổi về recall. Lượt hiển thị 30 phút không đạt. Không thay checkpoint mặc định, không điều khiển xe, cần kỹ sư duyệt trước mọi mục đích hạ nguồn.

[Bảng so sánh 16 lớp và từng khoảng thời gian](../work/lab-next15/comparison.md) · [Audit](../work/lab-next15/audit.json) · [Checkpoint](../work/lab-next15/v12d/model.pt)

## Dữ liệu và huấn luyện

- Train trên 563 frame, 12 epoch, RTX 3050 Laptop. Giữ nguyên backbone và thống kê BatchNorm của v11e. Tăng trọng số lỗi dương giả trong loss biên và Tversky. Hai checkpoint a và b lần lượt ở epoch 6 và 12. Cấu hình c và d nội suy đầu hiệu chỉnh với v11e và điều chỉnh độ ưu tiên lớp. V12d dùng 8% thay đổi tham số đầu hiệu chỉnh từ checkpoint b. [Log train](../work/lab-next15/train.log).
- So sánh cùng 184 frame thuộc 23 cảnh Part 1 ngoài mini. Kiểm tra lại thứ tự token và khớp ma trận nhầm lẫn v11e. Dùng 5.000 lần bootstrap theo cảnh, mức tăng mIoU +0,04757 điểm phần trăm có khoảng mô tả 95% [+0,02443, +0,06470]. Cấu hình và quy tắc được lựa chọn qua nhiều vòng trên tập này. Cần kiểm định độc lập.
- V12d giảm 304 voxel FP xe đạp, 421 voxel FP xe máy và 2.489 voxel FP người đi bộ, đồng thời giảm lần lượt 1, 2 và 173 voxel TP. Recall xe đạp 1,8332% xuống 1,8126%, xe máy 3,2771% xuống 3,0785%, người đi bộ 22,1078% xuống 21,7214%. Tăng IoU chủ yếu do giảm dự đoán thừa. Cọc tiêu và bề mặt phẳng khác cũng đóng góp vào mIoU. Occupancy IoU giảm từ 36,84258% xuống 36,84231%. Trên mini, mIoU giảm 11,50247% xuống 11,49295%.

## Chuyển động và cảnh báo

Dùng 81 frame mini, 26 cửa sổ dự báo, mỗi cửa sổ có ba mốc 0,5, 1 và 1,5 giây. Radar dùng Gaussian 7×7 với sigma 1,9 thay cho 1,55. Giữ kiểm tra vận tốc nhất quán. Mô hình sinh nhãn semantic. Hậu xử lý xác định kiểm tra cụm cột xe ở hai mốc dự báo liên tiếp và điểm LiDAR hiện tại trước khi mở rộng biên ưu tiên. Không sử dụng khung cảm biến tương lai.

- V12d tiêu chuẩn giảm 26 FN ưu tiên xuống 23 trong 312 sự kiện dịch ngang, gồm 4 ca được khôi phục và 1 FN mới. FP ưu tiên vẫn 13. Cảnh báo thô có 28 FN so với 27, FP vẫn 17. Hành lang gốc giữ 6 FP và không có ca dương.
- FN mới ở token f4f86af4da3b49e79497deda5c5f223a, mốc 1 giây, lệch +3,5 m. Khi giữ cùng nhãn v12d nhưng dùng lại sigma 1,55 cho kiểm tra cảnh báo, FN này biến mất. Kết quả phù hợp với ảnh hưởng của vùng lấy mẫu vận tốc lên vị trí dự báo.
- [Kiểm tra radar bổ sung](../work/lab-next15/v12d/dual.json) giữ sigma 1,9 cho flow, đồng thời giữ bằng chứng vật cản đã xác nhận từ sigma 1,55 trong lớp cảnh báo. Còn 22 FN, 13 FP ưu tiên dịch ngang, không có FN hay FP mới. Chỉ dùng sigma 1,55 cho lớp cảnh báo cũng đạt cùng số đếm. Chi phí p95 riêng tính thêm trường vận tốc và dự báo ba mốc là 12,89 ms. Chưa tính bước này vào benchmark hiển thị. Các cửa sổ mô phỏng không chứng minh an toàn vận hành.

## Độ trễ

- Kiểm chứng CUDA và dự báo C++ cuối cùng so với PyTorch và NumPy trên 51.840.000 nhãn mỗi phép so. P95 riêng bước dự báo cuối giảm 6,85 xuống 1,37 ms. [Kết quả đối chiếu](../work/lab-next15/v12d/forecast_verified.json).
- Lượt GPU thông thường v12d có 8 lần trễ trên 81 frame, p95 101,38 ms. [Bốn lượt xen kẽ](../work/lab-next15/paired.json) chồng thời gian radar với CUDA, dùng bộ đệm ghim và đo từ gói đã mã hóa trong RAM đến ba mốc dự báo. Cả bốn đều 0 lần trễ. V12d p95 81,31 và 81,30 ms. Không đồng nhất phép đo này với độ trễ từ worker tới trình duyệt.
- [Lượt 30 phút](../work/urban-qa-h7fgdk93/playwright.log) phát lại 81 đầu vào giải mã sẵn, chạy inference mới từng nhịp, tải nền 0,95 lõi. Thu 18.001 frame trong 1.802,996 giây. Có 8 đoạn đứt, thiếu 30 số thứ tự. Có 29 frame với cận trên từ 100 ms, 22 frame chắc chắn trễ khi trừ sai số đồng bộ 5,18 ms. Khoảng hiển thị lớn nhất 985,5 ms. Kiểm tra dừng ở ngưỡng tối đa trước bước restart.
- [Worker](../work/urban-qa-h7fgdk93/replay.log) ghi nhận 40 nhịp trễ ở chu kỳ 127, trong đó bỏ qua 29 nhịp. Tại sequence 10338, đánh thức muộn 93,26 ms, inference cùng radar 113,57 ms, dự báo và dựng ảnh 262,65 ms. Tiến trình tạo tải CPU cũng giảm thông lượng cùng giai đoạn. Không đủ dữ liệu quy nguyên nhân cho riêng GPU, WSL hoặc Next.js. Cần kiểm tra lập lịch và tài nguyên máy khi tái hiện. Không loại các mẫu này khỏi báo cáo.

[Lượt bổ sung 60 giây](../work/next-e2e-qh4g4rd_/summary.json) qua kiểm tra hiển thị, review và restart. Có 601 frame, 10,0034 Hz, p95 65,09 ms, max 81,09 ms. Giữ nguyên kết luận không đạt cho 30 phút. Tổng cộng 188 test pipeline và 10 test backend đã qua.

## Chạy lại trong WSL

Dùng môi trường rav25, .venv-web, Node và g++ cùng dữ liệu đã có. Các lệnh train, bench ghi lại các tệp cùng tên. Lệnh loaded tạo thư mục riêng và cập nhật báo cáo cả khi E2E thất bại.

```bash
bash tools/run_student_v12.sh train
bash tools/run_student_v12.sh bench
bash tools/run_student_v12.sh verify v12d
bash tools/run_student_v12.sh paired
bash tools/run_student_v12.sh dual
URBAN_SOAK_SECONDS=1800 bash tools/run_student_v12.sh loaded v12d
bash tools/run_student_v12.sh report
```
