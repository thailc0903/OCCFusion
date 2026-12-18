# Pipeline v4.2 · Đánh giá Drone và ConvGRU ngày 18–19/12/2026

**WebSocket đạt trong một lượt 30 phút. UDP chưa đạt.** Cả hai duy trì trung bình 10 Hz. Trên cùng bản Canvas mặc định, UDP trễ 4 khung ở lần đầu và 19 ở lần lặp. Tổng cộng 23/36.002 khung trễ, tương ứng 99,936% khung dưới 100 ms. Kết quả tốt nhất chưa lặp lại được. Giữ WebSocket làm lựa chọn cho demo có kỹ sư giám sát. Chưa xác nhận cam kết thời gian thực cho tất cả các khung.

## Điều kiện đo

WSL, RTX 3050 Laptop, Next.js production, Playwright Chromium headless, nhóm drone. Bộ phát và bộ nhận dùng loopback. Mỗi lượt phát 18.001 khung, gồm hai đầu mút của 18.000 khoảng 100 ms. Bộ phát lặp chuyến bay mô phỏng từ cảnh nuScenes, tăng timestamp và sequence liên tục. GPU xử lý từng khung, không phát lại kết quả dự đoán. Không có tải nền nhân tạo. Khởi động, nạp dữ liệu và biên dịch nằm ngoài cửa sổ 30 phút. Khung 0 nằm trong phép đo.

Độ trễ bắt đầu từ mốc phát dự kiến và kết thúc ở callback requestAnimationFrame thứ hai sau khi kiểm tra bản đồ đã vẽ. Bao gồm hàng đợi, truyền gói, suy luận, cập nhật DOM và cơ hội hiển thị. Đây là phép đo trình duyệt, chưa đo photon trên màn hình hoặc mạng UAV ngoài thực địa. Worker và trình duyệt đồng bộ qua đồng hồ đơn điệu. Tiêu chí nghiêm ngặt yêu cầu max cộng sai số và độ trôi nhỏ hơn 100 ms, |Hz − 10| < 0,1, đủ bốn bản đồ và đúng thứ tự. Công cụ cũng kiểm tra số khung, đồng hồ, tín hiệu cảm biến và hash ConvGRU.

UDP dùng XOR 32 làn, mã hóa tọa độ centimet, 19.487/1.917.543 gói dữ liệu và parity bị loại theo kênh mất gói theo cụm, cùng seed. Dấu kết thúc nằm ngoài kênh mất gói mô phỏng và được gửi hai lần từ lượt chạy lại. WebSocket dùng NDJSON, không chèn mất gói. Hai chế độ có điều kiện truyền khác nhau. Mẫu đo gồm các chu kỳ lặp, không đại diện cho 18.001 cảnh độc lập.

## Đối chiếu từng lượt 30 phút

Mọi lượt hoàn tất trong bảng đều hiển thị 18.001 khung, 0 thiếu, 0 trùng. Thời gian tính bằng ms. Cột cuối ghi số lần vượt hạn lần đầu ở worker / DOM / hiển thị. Tên thư mục là hậu tố của `work/drone-v41-`.

| Bản | Giao thức | Thư mục | Hz | p95 | p99 | Max | ≥100 ms | Vị trí |
|---|---|---|---:|---:|---:|---:|---:|---|
| v4.1 ban đầu | UDP | SRehxJK3 | 10,0005 | 65,06 | 79,76 | 196,26 | 40 | 16 / 9 / 15 |
| v4.1 ban đầu | WS | SRehxJK3 | 10,0003 | 39,81 | 46,71 | 113,21 | 3 | 0 / 1 / 2 |
| C++ và FEC chạy lại | UDP | RbCmvem6 | 10,0002 | 40,75 | 60,05 | 345,55 | 29 | 17 / 2 / 10 |
| C++ và gói float64 | WS | fD657REK | 10,0005 | 63,74 | 78,44 | 302,74 | 54 | 35 / 7 / 12 |
| v4.2 trước sửa Canvas | UDP | frQrvMK2 | 10,0002 | 46,98 | 56,98 | 296,28 | 11 | 0 / 5 / 6 |
| v4.2 trước sửa Canvas | WS | frQrvMK2 | 10,0005 | 47,63 | 58,93 | 123,83 | 1 | 0 / 1 / 0 |
| v4.2 Canvas | UDP | Ewxy0UBO | 10,0001 | 47,12 | 53,32 | 108,22 | 4 | 0 / 0 / 4 |
| v4.2 Canvas | WS | Ewxy0UBO | 10,0001 | 45,66 | 55,36 | 97,96 | 0 | 0 / 0 / 0 |
| Thử ưu tiên CUDA | UDP | tLfz8SBi | 10,0001 | 44,83 | 55,93 | 295,93 | 21 | 11 / 6 / 4 |
| v4.2 Canvas lặp mặc định | UDP | mV9QAYAj | 10,0001 | 46,48 | 55,68 | 199,58 | 19 | 6 / 2 / 11 |

Lượt UDP trong fD657REK dừng sau 10.309 khung với lỗi thiếu dấu kết thúc. Windows ghi nhận máy ngủ trong cửa sổ này. Không ghép đoạn lỗi với lượt khác. Đã bổ sung dấu dự phòng có kiểm tra sequence và dừng bộ phát khi receiver thoát lỗi. Các lượt đo lại dùng yêu cầu giữ máy thức tạm thời. Không đổi ngưỡng Playwright. Lượt kiểm tra nhanh L7mrPn8q có 301 khung, max 52,29 ms, không tính vào kết quả dài hạn.

## Phân tích bản Canvas

Cả hai lượt Ewxy0UBO dùng cùng bản dựng `work/next-e2e-c2af9i3h/frontend`. Worker khởi tạo JPEG, PNG và bộ kiểm tra trước khi báo sẵn sàng. Pose đồng bộ được tái sử dụng trong một scan, vẫn nội suy cho các điểm lệch giờ. C++ gộp phép chiếu và kiểm tra vật cản theo chiều cao. PNG dùng libdeflate khi có, dự phòng zlib. Canvas dùng bộ đệm CPU và truy vấn ảnh trong vùng bản đồ. Cả bốn bản đồ cuối được so khớp RGBA với PNG lưu trữ.

| Công đoạn | UDP p95 / max | WS p95 / max |
|---|---:|---:|
| Mốc phát đến lúc bắt đầu xử lý | 3,78 / 13,60 | 3,92 / 13,18 |
| Suy luận gồm việc chuyển dữ liệu và dự báo | 18,58 / 80,48 | 18,17 / 55,90 |
| Xử lý engine | 24,38 / 84,70 | 23,69 / 59,84 |
| Mốc phát đến khi worker hoàn tất | 31,23 / 89,82 | 31,51 / 79,64 |
| Worker hoàn tất đến DOM | 4,66 / 23,54 | 4,69 / 20,92 |
| React commit | 1,80 / 20,90 | 1,70 / 14,20 |

Các khoảng lồng nhau. Không cộng các phân vị. Sai số cộng độ trôi là 0,570 ms cho UDP và 0,683 ms cho WebSocket. WS đạt với biên trên 98,65 ms. So với v4.1, WS giảm 3 khung trễ xuống 0 nhưng p95 tăng 5,85 ms. UDP giảm 90% số khung trễ ở cặp đo này. Không có khung thiếu cảm biến hay dùng lại gói cũ trong hai lượt.

| ID UDP | Suy luận | Worker xong từ mốc phát | DOM từ mốc phát | Chờ hiển thị | Tổng |
|---|---:|---:|---:|---:|---:|
| 3468 | 78,81 | 88,42 | 91,12 | 9,50 | 100,62 |
| 5910 | 77,72 | 88,35 | 93,62 | 14,60 | 108,22 |
| 5911 | 74,84 | 89,53 | 92,92 | 14,60 | 107,52 |
| 14450 | 80,48 | 89,82 | 91,92 | 14,80 | 106,72 |

Cả bốn khung đều đến DOM trước hạn với dưới 9 ms còn lại. Thử đồ thị CUDA mức ưu tiên −1 và chu kỳ giữ nóng 2 ms thay cho 3 ms làm p95 giảm nhưng có 21 khung trễ trong đoạn 5227–5298. Khung 5241 dùng 16,90 ms suy luận trong 262,50 ms xử lý. Chưa có bằng chứng quy toàn bộ trễ cho GPU. Hai thay đổi được thử chung và tải hệ thống biến thiên theo thời gian. Giữ ưu tiên mặc định.

### Độ ổn định UDP

Ở lượt lặp, số khung trễ giảm 52,5% so với 40 khung ban đầu, nhưng max tăng 3,31 ms. Có 17 khung trễ trong khoảng ID 7383–7765 và hai khung 17188–17189. Khung 7522 đạt 199,58 ms, trong đó suy luận mất 38,82 ms, xử lý engine mất 92,76 ms, worker xong tại 176,54 ms và DOM cập nhật tại 183,08 ms. Trong cả lượt, độ trễ bắt đầu lớn nhất là 78,12 ms, suy luận tối đa 48,48 ms. Cần phân tách thời gian chờ lịch chạy của máy chủ, nhận gói, giải mã và ghi kết quả nếu điều tra tiếp. Không đủ bằng chứng kết luận nguyên nhân là mất gói, GPU hay một tiến trình cụ thể. Xem [đối chiếu lượt lặp](../work/v42/repeat.json) và [lượt đo cùng cặp](../work/drone-v41-Ewxy0UBO/comparison.json). Lượt lặp chỉ chạy lại UDP, dùng lại số đo WS từ Ewxy0UBO để tham chiếu.

## Độ chính xác offline

Dùng lại kết quả `work/v4/flow.json` và `work/v41/metrics.json`. So sánh cùng 26 cửa sổ, 81 đầu vào, 1.262 quỹ đạo. Học ConvGRU từ 147 cửa sổ thuộc 6 cảnh huấn luyện và 2 cảnh chọn checkpoint, epoch 18/20. Hai cảnh validation nuScenes mini nằm ngoài học trọng số. Hash checkpoint e7576c97f175bc6d1890c38b44382684d65f49b0dab653f58075b5038ae85119.

| Cấu hình | EPE động m/s | ADE m | FDE m | FP/FN thô | FP/FN ưu tiên |
|---|---:|---:|---:|---:|---:|
| v12d dual | 0,5291 | 0,4906 | 0,7299 | 17/28 | 13/22 |
| v4 tangential | 0,5702 | 0,5787 | 0,8643 | 17/26 | 15/20 |
| ConvGRU đơn | 0,5187 | 0,5002 | 0,7420 | 17/29 | 14/22 |
| ConvGRU và kiểm tra kết hợp | 0,5187 | 0,5002 | 0,7420 | 17/29 | 13/20 |

Trong 312 trường hợp dịch hành lang, ghép theo token, mốc thời gian và độ lệch cho thấy 186 TP và 20 FN của v4 giữ nguyên, 2 FP chuyển thành TN. Trên 78 trường hợp hành lang gốc, hai cấu hình ưu tiên có 6 FP và 72 TN, không có mẫu dương để tính recall. Bộ lọc được so sánh trên mini nên cần xác nhận độc lập. So với v12d, ADE/FDE còn tăng. Đây là đánh giá ưu tiên offline, không chứng minh độ chính xác cảnh báo trên drone hoặc tích hợp toàn bộ kiểm tra offline trong thời gian E2E. Chỉ dùng cho phân tích, cần kỹ sư duyệt.

## Tái lập

Trong WSL từ gốc dự án, với checkpoint và adapter đã có, chạy hai chế độ tuần tự bằng `bash tools/run_v42_soak.sh`. Để thử riêng ưu tiên UDP đặt `DRONE_V42_UDP_PRIORITY=1`. Giữ biến này tắt khi đối chứng. Mã thoát khác 0 khi kiểm tra nghiêm ngặt thất bại. Mỗi thư mục có cadence, timeline, render và báo cáo theo phút nếu chạy đủ cặp. Xem `work/v42/previous.json`, `work/drone-v41-frQrvMK2/comparison.json`, `work/drone-v41-Ewxy0UBO/comparison.json` và `work/v42/priority.json`. Các báo cáo ghép nhiều lượt ghi riêng nguồn từng chế độ. Nhóm kiểm thử gồm 16 kiểm thử v4.1/v4.2, 292 hồi quy, 19 backend. Nhật ký trong `work/v42/` gồm tests.log, regression.log và priority-tests.log.
