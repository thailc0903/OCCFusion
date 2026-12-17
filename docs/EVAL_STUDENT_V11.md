# Student v11 so với v10f

## Kết luận

Chọn v11e làm ứng viên nghiên cứu, giữ nguyên checkpoint mặc định. Cả ba lớp ưu tiên đều tăng recall voxel, nhưng precision và IoU của cả ba giảm. Mức tăng mIoU Part 1 chủ yếu đến từ cọc tiêu, bề mặt phẳng khác và xe tải. Mô hình chưa đủ cơ sở để dùng cho điều khiển xe. Đầu ra chỉ phục vụ phân tích và cần kỹ sư duyệt.

[Bảng chi tiết 16 lớp, ba chân trời dự báo, sự kiện, từng phút E2E](../work/lab-next14/comparison.md) · [Đối chiếu JSON](../work/lab-next14/audit.json) · [Nhật ký train](../work/lab-next14/train.log)

## Huấn luyện và lựa chọn

Dùng v10f làm điểm khởi tạo trên RTX 3050 Laptop. Khóa backbone, đầu phân lớp cũ và thống kê BatchNorm. Học tiếp đầu hiệu chỉnh trên 563 frame train với bốn crop 88×88 mỗi bước, ba crop tập trung vào các lớp ưu tiên và một crop ngẫu nhiên. Hàm mất mát gồm biên phân loại và Tversky mềm, loại bỏ voxel chưa biết. Huấn luyện 12 epoch trong khoảng 102 giây kể cả chuẩn bị cache.

- V11a và v11b lưu lần lượt ở epoch 6 và 12. Quy tắc mở rộng cảnh báo đầu tiên làm giảm 6 FN nhưng thêm 6 FP dịch ngang và 2 FP trên hành lang gốc. Loại cả hai.
- V11c, d, e nội suy tham số đầu hiệu chỉnh giữa v10f và v11b, sau đó hiệu chỉnh điểm theo lớp. V11e giữ 12% phần thay đổi trọng số. Cả ba chỉ bổ sung biên 1 ô ở nơi có ít nhất 4 cột phương tiện được xác nhận trong vùng 3×3, mỗi cột có tối thiểu 2 voxel phương tiện. Đây là bước kiểm tra hình học cho cảnh báo ưu tiên trong eval. Nhãn semantic và cảnh báo thô vẫn độc lập với biên này.
- Bù vận tốc cho ô thiếu radar từ ít nhất hai ô chuyển động phù hợp cùng lớp, cùng độ cao. Ngưỡng chuyển động giảm từ 2 xuống 1,5 m/s. Kiểm tra hướng và khoảng trống vẫn giữ nguyên.

Part 1 gồm 184 frame thuộc 23 cảnh ngoài mini. Kiểm tra lại ma trận v10f và thứ tự token. Hiệu chỉnh, lựa chọn và thử quy tắc hình học trên cùng tập phát triển làm kết quả có nguy cơ lạc quan. Mức tăng mIoU +0,04253 điểm phần trăm với khoảng bootstrap theo cảnh [+0,01454, +0,06529] chỉ mô tả tập này.

| Lớp | Δ TP voxel | Δ FP voxel | Δ recall (điểm %) | Δ IoU (điểm %) |
|---|---:|---:|---:|---:|
| Xe đạp | +1 | +301 | +0,02060 | −0,04417 |
| Xe máy | +2 | +417 | +0,19861 | −0,05172 |
| Người đi bộ | +73 | +1.289 | +0,16306 | −0,06748 |

## Dự báo và cảnh báo

Mini có 81 frame và 26 cửa sổ dự báo. EPE động giảm 0,529923 xuống 0,529357 m/s, nhưng ADE tăng 0,48947 lên 0,49123 m và FDE tăng 0,72877 lên 0,73125 m. Cải thiện vận tốc trung bình chưa chuyển thành cải thiện quỹ đạo. mIoU mini giảm từ 11,50299% xuống 11,50247%.

Trên 312 hành lang dịch ngang, cảnh báo ưu tiên sửa được một FN ở mốc 0,5 giây, lệch +3,5 m, token 8092909473464f80b9f791a4d31ddcb8. Không có FP hoặc FN mới. FN ưu tiên còn 8, 8 và 10 theo thứ tự các mốc 0,5 / 1 / 1,5 giây. Cảnh báo thô vẫn có 27 FN và 17 FP. Cả 78 hành lang gốc không có ca dương, không suy rộng về độ an toàn.

## Next.js và CUDA

Lượt 30 phút dùng 81 frame nuScenes lặp lại, đầu vào giải mã sẵn, suy luận CUDA mới tại mỗi tick. So khớp 51.840.000 nhãn với đường PyTorch không gộp kernel. Không thay thế đánh giá với cảm biến trực tiếp. Benchmark 81 frame có tính giải mã ghi nhận response p95 80,08 ms và max 86,27 ms. Phép đo trình duyệt bắt đầu từ thời điểm hẹn của worker và kết thúc khi cả hai ảnh đã giải mã, có kích thước đúng và hiển thị trong DOM.

[Log E2E 30 phút](../work/urban-qa-0j3yqqbh/playwright.log) · [Worker](../work/urban-qa-0j3yqqbh/replay.log)

- 18.001 frame trong 1.800,0113 giây, không mất số thứ tự. Tải nền khoảng 0,95 lõi CPU. Trung bình 54,14 ms, p95 76,60 ms, p99 82,70 ms, max 154,10 ms. Tần số 9,99994 Hz.
- Không đạt điều kiện mọi frame dưới 100 ms. Có 9 cận trên từ 100 ms, một ở phút 1 và tám ở phút 7. Sai số đồng bộ 5,376 ms. Hai frame 3840 và 3978 chắc chắn vượt 100 ms ngay cả khi trừ toàn bộ sai số.
- Frame 3840 có worker 96,73 ms và cận trên hiển thị 119,80 ms. Frame 3978 có cận trên 154,10 ms trong chu kỳ có worker tối đa 82,04 ms. Phần sau worker và sai số đo góp ít nhất 72 ms vào cận trên của frame này. Chưa đủ log để quy kết riêng cho proxy, mạng hoặc trình duyệt.
- 222 chu kỳ worker hoàn chỉnh không có lần trễ hạn. Lượt dài dừng ở assertion độ trễ trước kiểm tra restart. Các lượt ngắn được ghi riêng. V10f chỉ có hai lượt 5 phút trước đó, không dùng để khẳng định độ bền tương đương.

Lượt bổ sung 30 giây đã qua [Playwright và kiểm tra restart](../work/next-e2e-7tq8dszq/summary.json) với 301 frame hiển thị, max 86,93 ms. Sau cửa sổ đo, worker ghi nhận sequence 327 mất 115,23 ms trước khi lease hết hạn. Vì tiêu chí tổng hợp xét cả worker nên lượt ngắn vẫn được ghi là không đạt. Bộ test hồi quy gồm 184 test pipeline và 10 test backend đã qua.

## Tái lập trong WSL

Từ thư mục gốc với cache train, dữ liệu và môi trường của dự án. Các lệnh train và bench ghi lại các tệp cùng tên. Sao lưu kết quả hiện có nếu cần giữ nhiều lần đo.

```bash
bash tools/run_student_v11.sh train
bash tools/run_student_v11.sh bench
bash tools/run_student_v11.sh verify v11e
URBAN_SOAK_SECONDS=1800 bash tools/run_student_v11.sh loaded v11e
bash tools/run_student_v11.sh report
```
