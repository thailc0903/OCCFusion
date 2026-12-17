# Student v4 trên nuScenes · 17/12/2026

[Bảng 16 lớp, flow, cảnh báo và đường dẫn bằng chứng](../work/lab-next9/eval-GsBNOf/comparison.md) và [kết quả kiểm tra](../work/lab-next9/eval-GsBNOf/checks.json).

**Giữ v1 làm mốc semantic và v4 Weighted làm đối chứng cảnh báo.** V4 Weighted có cùng số cảnh báo giả, giảm một bỏ sót, không phát sinh bỏ sót mới so với v1 và đạt tiêu chí trình duyệt trong lượt này. EPE, ADE, FDE đều cao hơn v1. Chưa thay checkpoint mặc định.

## Nhận diện

184 frame ở 23 cảnh trong 1.203 frame dự kiến của tập lấy mẫu Trainval, stride 5. Cả bốn phiên bản dùng cùng token và cùng ma trận đối chứng v1. mIoU v4 đạt 13,5691%, hơn v1 khoảng 0,0024 điểm %. Khoảng bootstrap 95% theo cặp cảnh với 5.000 lần lấy mẫu là −0,00056 đến +0,00582 điểm %. Chưa đủ bằng chứng về cải thiện ổn định. Các cảnh đã dùng để phân tích lỗi nhiều lần.

| Lớp | TP v1 → v4 | FP v1 → v4 | FN v1 → v4 | Recall v4 | Cảnh có TP / có nhãn |
|---|---:|---:|---:|---:|---:|
| bicycle | 87 → 87 | 1.689 → 1.620 | 4.768 → 4.768 | 1,7920% | 2/16 |
| motorcycle | 27 → 27 | 1.977 → 1.991 | 980 → 980 | 2,6812% | 3/6 |
| pedestrian | 9.638 → 9.628 | 47.818 → 47.682 | 35.129 → 35.139 | 21,5069% | 19/20 |

Đơn vị là voxel. Mức tăng IoU xe đạp đến từ giảm FP. Người đi bộ vẫn thấp hơn mục tiêu recall 24,4622% khoảng 2,96 điểm %. V4 chỉ điều chỉnh đầu ra từng ô và ràng buộc theo v1 nên khả năng sửa trường hợp thiếu bằng chứng cục bộ có thể bị hạn chế.

## Dự báo và cảnh báo trên mini

Đối chiếu cùng 81 frame và 26 cửa sổ. V4 Weighted giảm EPE của nhóm đứng yên từ 0,14631 xuống 0,14542 m/s nhưng tăng EPE nhóm đang di chuyển từ 3,03236 lên 3,03892 m/s so với v1. EPE gộp 0,532881 cao hơn mức 0,528412 của v2 Weighted.

Hành lang gốc có 6 FP, 72 TN, không có ca dương nên recall không xác định. Trong 312 tình huống dịch ngang, v4 Weighted có 179 TP, 17 FP, 27 FN và 89 TN ở cả mức thô và ưu tiên. Ca được sửa ở token `609d5177362340458a3bfd4949cd1e64`, 1,5 s, −7 m. Hai mức cho cùng kết quả trên v4 nên bộ lọc chưa giảm FP. Các tình huống dịch ngang là mô phỏng trên cùng các cửa sổ.

## Next.js dưới tải xấp xỉ một lõi CPU

Mỗi lượt 301 frame replay có preload. Cận trên độ trễ tính theo đồng hồ đơn điệu. V1 và v4 Weighted đạt. V4 thường vượt ngưỡng ở sequence 71, cận trên 102,671 ms, độ rộng bất định đồng hồ 20,79 ms. Worker trong chu kỳ đó có max 46,01 ms. Chưa xác định được nguyên nhân cụ thể sau worker. Cả ba lượt đều không đứt chuỗi. V4 Weighted có khoảng cách giữa hai lần hiển thị lớn nhất 133 ms, khác với độ trễ từ tick đến hiển thị tối đa 84,781 ms. Chưa kiểm tra cảm biến trực tiếp hay độ ổn định dài hạn.

## Thử nghiệm v5

Đóng băng v1 và học hiệu chỉnh từ vùng 3×3 cho ba lớp VRU, giới hạn biên độ một đơn vị logit. Nhánh mới thêm 7.744 tham số và có chi phí inference cần đo. Thử giữ vận tốc radar đơn lẻ từ 2 m/s trong vùng xa, kiểm tra lại cả nhóm đứng yên. Tầng ưu tiên offline thử yêu cầu bằng chứng mạnh hơn quanh cột tĩnh mỏng. Đối chiếu FN mới với cả v1 lẫn v4 Weighted. Worker tái sử dụng lịch sử JSON đã mã hóa. Dùng `bash tools/run_student_v5.sh bench` rồi `bash tools/run_student_v5.sh loaded` và `bash tools/run_student_v5.sh report`.
