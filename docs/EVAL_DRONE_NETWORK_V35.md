# Drone v3.5 · GPU và Next.js khi có tải nền và mất dữ liệu

**D đạt 30 phút cho từng giao thức** với SHA-256 chạy ưu tiên thấp, chiếm 50% một lõi. Cả 36.002 khung đều dưới 100 ms, đủ 4 bản đồ, không thiếu, trùng hoặc đảo thứ tự. Sau khi cộng biên sai số, đỉnh UDP là 78,15 ms và WS là 74,91 ms. Với tải cùng ưu tiên, bản C vẫn còn 2 khung UDP trễ. Đây là kết quả đo theo cấu hình, chưa bảo đảm cho tải nền bất kỳ.

## Cấu hình

Ngày 18/12/2026. RTX 3050 Laptop 4 GiB, WSL hai CPU logic. Mỗi lượt 30 phút, 18.001 mốc từ 0 đến 1.800 s. Student v12d single-pass, giữ nóng CUDA, không Teacher, Next.js production và Playwright Chromium. Chạy tuần tự, cùng bản build với [v3.5 B](EVAL_DRONE_V35.md). Nạp trước dữ liệu cảm biến của một quỹ đạo 30 giây lặp 60 lần. Suy luận lại trên GPU từng khung.

- SHA-256 chạy trong một tiến trình riêng khoảng 5 ms trên mỗi chu kỳ 10 ms. Đo CPU bằng thời gian CPU thực chia cho thời gian tiến trình tồn tại. Kiểm tra tiến trình bao phủ thời gian từ phát tới worker hoàn thành. Không tạo tải nền GPU riêng.
- Trên UDP và WebSocket loopback thật, bên phát giữ từng lượt quét thêm 4–12 ms, phân bố đều, trung bình đặt trước 8,015 ms. Mỗi bản ghi cảm biến và mỗi phần dự phòng có xác suất mất độc lập 1%, seed 12. Giữ tick để đo khung kể cả khi thiếu cảm biến. Cùng chuỗi giả ngẫu nhiên cho 5 nguồn, dành riêng 2 lần rút cho dự phòng ở cả ba cấu hình.
- Mô phỏng ở tầng ứng dụng trước khi ghi socket. WebSocket gộp NDJSON cùng tick vào một message TCP. UDP gửi từng dòng một datagram. Chưa đo mất phân mảnh IP, TCP truyền lại, đảo thứ tự, mất tick hay mất cả cụm dài. Datagram lớn trên loopback cần phân mảnh hoặc đổi giao thức khi triển khai với MTU thực.
- Đo từ lịch phát dự kiến, gồm cả thời gian xử lý dự phòng và chờ mạng đến sau cập nhật DOM, Canvas và hai callback requestAnimationFrame. Yêu cầu đủ 4 bản đồ từng ID, pixel cuối khớp PNG, không trùng hoặc thiếu, |Hz − 10| < 0,1 và max cộng sai số đồng hồ cùng độ trôi dưới 100 ms. Kiểm tra thời gian trong Chromium, chưa đo màn hình vật lý hoặc UAV. Kiểm chứng an toàn chạy bất đồng bộ. Chỉ phân tích.

## So sánh toàn trình

Mỗi dòng bên dưới là một lượt độc lập. Dòng tham chiếu không có tải chủ động và không gây mất gói. p95, p99 và max tính bằng ms. Cột thiếu bản đồ đếm khung chỉ vẽ được 3 trong 4 lớp.

| Bản | Giao thức | CPU nền (% một lõi) | Hz | p95 | p99 | Max | Trễ | Thiếu bản đồ | Đạt |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| v3.5 B tham chiếu | WS | – | 10.00012 | 34.42 | 39.62 | 87.32 | 0 | 0 | Có |
| A gốc có tải | UDP | 50.31 | 10.00012 | 44.61 | 50.61 | 93.71 | 0 | 1 | Không |
| A gốc có tải | WS | 50.31 | 10.00011 | 44.61 | 53.61 | 112.11 | 2 | 1 | Không |
| B XOR hai phần | UDP | 50.26 | 10.00012 | 44.34 | 47.04 | 107.34 | 1 | 0 | Không |
| B XOR hai phần | WS | 50.27 | 10.00021 | 44.37 | 46.87 | 113.87 | 3 | 0 | Không |
| C đóng gói | UDP | 50.32 | 10.00012 | 43.34 | 50.84 | 118.04 | 2 | 0 | Không |
| C đóng gói | WS | 50.29 | 10.00006 | 43.20 | 45.80 | 83.70 | 0 | 0 | Có |
| D đóng gói và ưu tiên | UDP | 50.00 | 10.00013 | 42.31 | 44.71 | 77.61 | 0 | 0 | Có |
| D đóng gói và ưu tiên | WS | 50.00 | 10.00012 | 42.54 | 45.04 | 74.34 | 0 | 0 | Có |

Cả 8 lượt có đủ 18.001 ID duy nhất, không trùng. D giữ cấu hình C và chỉ điều chỉnh tiến trình tạo tải SHA-256 trong WSL bằng nice +10, bù thời gian CPU bị gián đoạn về mức 5 ms mỗi 10 ms. Không thay ưu tiên hệ thống hay tiến trình khác. So với A, max giảm 16,10 ms ở UDP và 37,76 ms ở WS. Hai ID WS 8065 và 8581 còn 38,64 và 36,74 ms. ID 13690 đủ bốn lớp sau 32,41 ms ở UDP và 32,94 ms ở WS. Hai ID UDP từng trễ ở C đạt 41,41 và 33,91 ms ở D.

## Thời gian từng bước

| Bản | Luồng | p95 inference ms | p95 lịch phát đến xuất bản ms | p95 React và Canvas ms | ID trễ |
|---|---|---:|---:|---:|---|
| A | UDP | 9.05 | 29.32 | 1.20 | Không |
| A | WS | 8.91 | 28.93 | 1.10 | 8065, 8581 |
| B | UDP | 8.50 | 27.57 | 1.10 | 4179 |
| B | WS | 8.44 | 28.13 | 1.10 | 12629, 13474, 13481 |
| C | UDP | 8.79 | 27.33 | 1.10 | 7279, 17456 |
| C | WS | 8.56 | 27.05 | 1.10 | Không |
| D | UDP | 8.43 | 26.33 | 1.00 | Không |
| D | WS | 8.23 | 26.41 | 1.00 | Không |

Ở A, cả hai chế độ đều mất dữ liệu xe quá cửa sổ 150 ms tại ID 13690 nên giao diện không có bản đồ vùng quan sát thêm. UDP qua kiểm tra thời gian Playwright nhưng trượt kiểm tra đủ lớp. Ở B, khung UDP 4179 xuất bản sau 74,95 ms, DOM sau 80,34 ms và đợi thêm 27 ms tới callback vẽ. Giảm p99 vẫn chưa giải quyết mọi đỉnh trễ.

## Tính toàn vẹn và chi phí

Mỗi lượt mất cùng 890/90.005 bản ghi nguồn, gồm camera 190, LiDAR 180, radar 183, pose 174, xe 163. Thống kê số lần sử dụng lại bản ghi có tuổi lớn hơn 0 theo từng nguồn, không cộng nhầm thành số khung bị mất. Worker chỉ sử dụng dữ liệu quá khứ trong cửa sổ 150 ms. Mất liên tiếp vẫn có thể làm thiếu nguồn.

| Bản | Khôi phục CRC hợp lệ | Chưa khôi phục | Dùng lại bản ghi cũ | Nguồn vắng hoàn toàn | Byte gửi mỗi lượt |
|---|---:|---:|---:|---:|---:|
| A | 0 | 890 | 875 | 15 | 2.035.699.640 |
| B | 844 | 46 | 46 | 0 | 3.293.236.729 |
| C và D, mỗi lượt | 856 | 34 | 34 | 0 | 2.648.240.436 |

C và D khôi phục 96,18% bản ghi nguồn bị mất, gồm 185 camera, 170 LiDAR, 178 radar, 164 pose và 159 xe. Mất thêm 159 gói dự phòng. Còn 34 lần dùng dữ liệu cũ 100 ms, gồm 5 camera, 10 LiDAR, 5 radar, 10 pose và 4 xe. Số byte tăng 30,1% so với A và giảm 19,6% so với B. Chưa đo thay đổi mIoU hay độ chính xác dự báo do dùng lại dữ liệu.

Ở A có 4 lượt thiếu camera, 4 LiDAR, 6 radar và 1 xe. B dùng XOR trên các bản ghi cùng mốc, chỉ sửa được một lỗi mất nếu đủ các phần dự phòng. Mất thêm 322/36.002 phần dự phòng. Đối chiếu CRC32, loại nguồn, mốc thời gian và kiểm tra schema đầu vào trước khi dùng. CRC32 chỉ kiểm tra lỗi dữ liệu. Chi phí byte tính NDJSON thực gửi gồm dự phòng, bỏ qua tick và header giao thức.

C giữ NDJSON, đóng gói mảng điểm theo float64 little-endian và Base64. Chỉ lược cột thời gian toàn 0 khi khai báo đồng bộ. Bản ghi dự phòng gộp thành một phần nếu đủ nhỏ. Kiểm tra khớp giá trị từng điểm trên một vòng, điểm nối vòng và ID cuối. Gói lớn nhất đã kiểm tra 51.485 byte. 69 kiểm thử Python đạt. Tải máy không cố định giữa các lượt nên chưa thể quy toàn bộ chênh lệch độ trễ cho thay đổi code.

## Bằng chứng và chạy lại

- A trong `work/drone-soak-hgsHC1gB`, B trong `work/drone-soak-x7eINTBf`. Khi tổng hợp B, Bash báo lỗi đọc script sau khi lưu dữ liệu cả hai chế độ. Đã tái tạo summary và network từ JSON gốc bằng hai công cụ báo cáo.
- C trong `work/drone-soak-dcSb0fAK`, D trong `work/drone-soak-LEnSZczf`. Bảng đối chiếu A và D trong `network.json` của D. Cấu hình này bật theo yêu cầu trong mô phỏng socket, không tự thay đổi giao thức thiết bị thực.
- JSON gồm từng mẫu hiển thị, timeline worker, trace commit, tổng hợp theo phút. Kết quả gốc được giữ kể cả khi trượt.

Chạy ở gốc repo trong WSL với Node và môi trường Python đã cấu hình. Mỗi lệnh soak chạy lần lượt UDP và WebSocket, trả mã lỗi nếu có lượt trượt.

```bash
DRONE_QA_CHANNEL=plain DRONE_QA_COUNT=18001 bash tools/run_drone_soak.sh
DRONE_QA_CHANNEL=xor DRONE_QA_COUNT=18001 bash tools/run_drone_soak.sh
DRONE_QA_CHANNEL=compact DRONE_QA_COUNT=18001 bash tools/run_drone_soak.sh
DRONE_QA_BATCH=1 DRONE_QA_CHANNEL=compact DRONE_QA_COUNT=18001 bash tools/run_drone_soak.sh
.venv-web/bin/python -m tools.drone_network_report work/drone-soak-hgsHC1gB work/drone-soak-LEnSZczf
```
