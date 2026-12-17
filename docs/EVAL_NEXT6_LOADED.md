# Urban ADAS Lab · Kết quả Next.js dưới tải CPU ngày 17/12/2026

## Đo lại bằng đồng hồ đơn điệu

Kết quả mới từ `work/lab-next6/loaded-clock-v2.log`. Mỗi cấu hình đo 301 frame. Báo cáo dùng cận trên độ trễ tính từ lịch cấp gói tới lúc Chromium quan sát cặp ảnh. Không so sánh trực tiếp các cận trên này với số đo theo giờ hệ thống của lượt trước.

| Mô hình | p95 ms | Max ms | Khoảng bất định đồng bộ ms | E2E | Thư mục trong work/ |
|---|---:|---:|---:|---|---|
| VRU | 88,08 | 104,08 | 21,90 | Chưa đạt | urban-qa-3xhmib8l |
| Rare | 94,87 | 126,57 | 25,20 | Chưa đạt | urban-qa-3kda5yk_ |
| Student | 76,69 | 93,09 | 19,31 | Đạt | urban-qa-otosnw04 |
| Local | 80,91 | 113,71 | 20,87 | Chưa đạt | urban-qa-v1r6_iqw |

Student đạt 9,995 Hz với tải tương đương 1,004 lõi CPU. Ba cấu hình còn lại có ít nhất một mẫu không chứng minh được độ trễ dưới 100 ms. Đây là phép đo replay sau nạp trước, chưa kiểm chứng cảm biến trực tiếp. Cấu hình Student tiếp tục làm đối chứng cho vòng tinh chỉnh kế tiếp.

## Lượt đầu theo đồng hồ hệ thống

Lượt `work/lab-next6/eval-YkFFXP` dùng 301 cặp ảnh BEV cho mỗi cấu hình, khoảng 30 giây mỗi lượt. Dữ liệu nuScenes mini đã giải mã trước. Tải nền là một tiến trình băm SHA-256 trên CPU. Tất cả chuỗi số thứ tự liên tục. Phép đo kết thúc khi Chromium quan sát hai ảnh đã tải tại requestAnimationFrame.

| Cấu hình | Hz | p50 ms | p95 ms | Max ms | Kết quả E2E | Log trong work/ |
|---|---:|---:|---:|---:|---|---|
| VRU | 9,990 | 56,58 | 57,58 | 73,94 | Đạt, đã kiểm tra restart | urban-qa-_tgg4s4t |
| Rare | 9,989 | 58,34 | 59,34 | 108,34 | Một mẫu vượt ngưỡng tại chỉ số 270 | urban-qa-76ymypem |
| Student | 9,995 | 53,91 | 70,91 | 86,45 | Đạt, đã kiểm tra restart | urban-qa-yl073obv |
| Local | 9,989 | — | — | — | Mẫu thứ 12 âm 2.795,71 ms, loại phép đo latency | urban-qa-n12pk9et |

Rare và Local dừng ở bước kiểm tra độ trễ, chưa kiểm tra khởi động lại. Các chu kỳ GPU hoàn tất trong log của hai lượt này đều không bỏ gói hoặc trễ hạn. Chưa đủ bằng chứng quy nguyên nhân cho riêng GPU hay giao diện.

Các lượt trên dùng thời gian hệ thống. Lần chạy sau sẽ dùng đồng hồ đơn điệu và đo khoảng chênh lệch giữa API và Chromium trước và sau phép thử. Kiểm tra ngưỡng 100 ms dùng cận trên của độ trễ, với giả định chênh lệch đồng hồ ổn định. Không sửa số liệu cũ.

## Lựa chọn mô hình

Student đạt ngân sách hiển thị trong lượt thử. Trên Part 1, mIoU của Student 13,5667% và Rare 13,5650%. Recall người đi bộ của Student 21,529% còn thấp hơn VRU 24,462%. Số voxel người đi bộ dự đoán thừa của Student là 47.818 so với 12.428 của Rare. Trên mini, Student có 17 cảnh báo sai ở hành lang dịch ngang so với 13 của VRU và 11 của Rare. Local cho cùng EPE với Student. Chưa thay mô hình mặc định.

Xem [bảng so sánh các lớp và cảnh báo](../work/lab-next6/eval-YkFFXP/comparison.md). Bảng này được tạo lại sau mỗi lần chạy.
