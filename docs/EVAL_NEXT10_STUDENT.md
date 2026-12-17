# Student v5 · nuScenes và Next.js · 17/12/2026

[So sánh 16 lớp và chuỗi kết quả v1–v5](../work/lab-next10/eval-HmutN1/comparison.md) · [Tiêu chí và bằng chứng E2E](../work/lab-next10/eval-HmutN1/checks.json) · [Thử nghiệm hậu xử lý CPU](../work/lab-next10/eval-HmutN1/offline_postprocess.json)

## Kết luận cho lab

V5 Weighted đạt 9,990 Hz, độ trễ tối đa 84,313 ms và FDE thấp nhất trong các cấu hình đã chạy. Chưa vượt mIoU của v4, EPE của v2 Weighted hoặc ADE của v2 thường. Giữ v5 Weighted làm đối chứng cho lần đo tiếp theo. Chưa thay cấu hình mặc định.

## Occupancy

184 frame của 23 cảnh Trainval Part 1 đã được dùng lặp lại để phân tích lỗi. Mức thay đổi mIoU của v5 so với v4 là −0,0152 điểm %. Riêng pedestrian giảm 0,2294 điểm %, tương ứng khoảng −0,0143 điểm % trong trung bình 16 lớp. Khoảng bootstrap theo cặp cảnh của pedestrian so với v1 là [−0,41527, −0,05110] điểm %, của mIoU là [−0,02661, +0,00209]. Các khoảng này chỉ mang tính thăm dò.

| Lớp | TP v1 → v5 | FP v1 → v5 | FN v1 → v5 | Cảnh có TP / có GT |
|---|---:|---:|---:|---:|
| bicycle | 87 → 87 | 1.689 → 1.549 | 4.768 → 4.768 | 2/16 |
| motorcycle | 27 → 28 | 1.977 → 1.984 | 980 → 979 | 3/6 |
| pedestrian | 9.638 → 10.371 | 47.818 → 57.059 | 35.129 → 34.396 | 19/20 |

Đơn vị là voxel. Trong 9.241 FP người đi bộ tăng thêm so với v1, 4.216 đến từ vùng trống và 2.470 từ công trình. Recall 23,1666% còn thiếu 1,2956 điểm % so với VRU. Số cảnh có TP xe hai bánh không tăng.

## Độ trễ khi tải CPU khoảng một lõi

Mỗi cấu hình đo 301 frame sau khi nạp sẵn dữ liệu. Không mất số thứ tự. V1 vượt cận 100 ms tại sequence 242. V5 thường đạt 9,989 Hz với p95/max 80,583/95,883 ms. V5 Weighted đạt 9,990 Hz với p95/max 82,013/84,313 ms. Khoảng cách hiển thị tối đa lần lượt là 117,4 và 118,8 ms. Đây là hai lượt replay khoảng 30 giây. Chưa chứng minh nhịp cố định từng frame hay hiệu năng cảm biến trực tiếp dài hạn.

## Hậu xử lý trên 26 cửa sổ mini đã lưu

Chạy lại bằng `"$HOME/.venvs/rav25/bin/python" -m tools.urban_lab.audit_v5_replay`. Script đối chiếu dự báo gốc trước khi thử thay đổi. Dùng cùng nhãn semantic v5, không chạy lại GPU.

| Phương án | EPE m/s | ADE m | FDE m | FP/FN ưu tiên dịch ngang |
|---|---:|---:|---:|---:|
| v5 Weighted | 0,532413 | 0,501145 | 0,741035 | 17/27 |
| Chỉ lọc tán cây cao | 0,532413 | 0,501145 | 0,741035 | 15/27 |
| Thêm vận tốc từ ô lân cận | 0,532047 | 0,500543 | 0,740295 | 15/27 |

Lọc mọi cột cây mỏng gây một FN mới nên đã loại bỏ phương án này. Chỉ hạ ưu tiên tán cây ở mép trên dải kiểm tra có khoảng trống ngay dưới, tiếp tục phía trên và thiếu bằng chứng trực tiếp. Hai FP được sửa cùng một token bắt đầu bằng 048a45, tại 1 và 1,5 giây, lệch −3,5 m. Không phát sinh FN mới trên tập này. Cảnh báo thô vẫn là 17 FP và 27 FN trên 312 tình huống dịch ngang. Hành lang gốc có 6 FP, 72 TN, không có ca dương để đo recall.

## V6 chưa đo GPU

Dùng checkpoint v5, chỉ cập nhật hàng đầu ra người đi bộ của nhánh hiệu chỉnh. Hạn chế tăng FP mềm so với v1 và tăng trọng số cho vùng trống, công trình. Logit xe hai bánh được giữ lại nhưng nhãn argmax vẫn có thể đổi. Weighted thử bổ sung vận tốc khi có ít nhất hai ô kề cùng lớp và độ cao với chuyển động nhất quán, không ghi đè radar trực tiếp. Đánh giá cảnh báo ưu tiên offline. Cần kiểm chứng trên cảnh độc lập trước khi kết luận hiệu quả tổng quát.
