# Drone v3.4 · E2E 10 Hz trong 30 phút

## Điều kiện và cách đọc kết quả

Đo từng chế độ riêng trên RTX 3050 Laptop 4 GiB, WSL hai CPU logic, Next.js production, Chromium Playwright. 18.001 mốc phát cách nhau 100 ms, từ giây 0 đến giây 1.800. Dùng Student v12d single-pass và DRONE_KEEP_WARM=1. Tái sử dụng gói cảm biến thô của một quỹ đạo 30 giây từ cùng một cảnh nuScenes, 60 vòng, ID và thời gian tăng liên tục. Suy luận lại cho mỗi khung. Không cố ý làm mất gói. Replay có prior Teacher cùng cảnh, WebSocket dùng hai tiến trình loopback không có Teacher.

Độ trễ bắt đầu từ lịch phát dự kiến, bao gồm mọi trễ phát, đường truyền WS nếu có, chuẩn bị, inference, dự báo, xuất bản, API, proxy Next.js, cập nhật DOM, vẽ các bản đồ và hai lần requestAnimationFrame. Worker không chờ kết quả kiểm chứng an toàn bất đồng bộ của chính khung đó. Đo lần vẽ trên trình duyệt, chưa đo quét màn hình vật lý, mạng vô tuyến hay phần cứng UAV thực. Không suy rộng thành bảo đảm thời gian thực cứng.

Tiêu chí đạt gồm đúng thứ tự, đủ ID duy nhất, đúng số khung worker, không có khung trễ, |Hz − 10| < 0,1, kiểm tra đồng hồ và max + sai số đo + độ trôi < 100 ms. Dùng CLOCK_MONOTONIC trong WSL, đối chiếu performance.now của trình duyệt trước và sau. Bản canvas đo thêm chênh lệch giữa thời gian tường và thời gian đơn điệu mỗi 15 giây, loại lượt có bước nhảy từ 10 giây trở lên. Chỉ dùng đồng hồ đơn điệu cho độ trễ.

## So sánh cùng 18.001 mốc

Tất cả độ trễ tính bằng ms, trễ khi ≥100 ms. Các thống kê dùng lần hiển thị đầu tiên của mỗi ID. ID lặp vẫn làm trượt bài kiểm tra. P95 và p99 tính theo thứ hạng gần nhất phía trên.

| Bản | Luồng | Hz | Khung duy nhất | Thiếu | Trùng | Trễ | p95 | p99 | Max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cũ | Replay | 9.99892 | 17999 | 2 | 1 | 31 | 62.12 | 80.02 | 167.22 |
| Cũ | WebSocket | 9.99956 | 18000 | 1 | 1 | 51 | 63.42 | 81.12 | 321.02 |
| A | Replay | 9.99993 | 18001 | 0 | 0 | 1 | 56.24 | 64.04 | 102.64 |
| A | WebSocket | 10.00003 | 18001 | 0 | 0 | 1 | 57.17 | 62.67 | 107.07 |
| B | Replay | 10.00012 | 18001 | 0 | 0 | 2 | 55.81 | 61.61 | 200.51 |
| B | WebSocket (gián đoạn) | 10.00012 | 18001 | 0 | 0 | 49 | 57.29 | 70.09 | 297.39 |
| C | Replay | 10.00012 | 18001 | 0 | 0 | 3 | 33.40 | 36.60 | 139.50 |
| C | WebSocket | 10.00024 | 18001 | 0 | 0 | 1 | 35.29 | 43.79 | 115.59 |

**Kết quả cuối ngày 18/12/2026.** Cả hai đạt tần số mục tiêu, 36.002 khung duy nhất và không mất hay lặp khung. Số khung trễ giảm từ 82 xuống 4 (−95,12%). Cả hai bài strict vẫn trượt. Bản C có p95 và p99 tốt nhất. Bản A có ít khung trễ Replay hơn. Các lượt chạy khác thời điểm nên chưa thể tách ảnh hưởng của tải nền ra khỏi hiệu quả thay đổi mã.

### Bốn khung vượt ngưỡng của bản C

Worker, DOM và E2E là các mốc cộng dồn từ lịch phát. Hai cột chuyển tiếp là thời lượng chênh lệch, gồm cả chờ lập lịch.

| Luồng | ID | Worker | Worker → DOM | DOM | DOM → hiển thị | E2E |
|---|---:|---:|---:|---:|---:|---:|
| replay | 14419 | 30.78 | 96.12 | 126.90 | 12.60 | 139.50 |
| replay | 14512 | 94.81 | 15.30 | 110.10 | 3.00 | 113.10 |
| replay | 14405 | 45.71 | 45.69 | 91.40 | 15.40 | 106.80 |
| ws | 13477 | 87.49 | 14.30 | 101.79 | 13.80 | 115.59 |

Worker không vượt 100 ms ở cả hai lượt. Replay có inference p95 8,37 ms, phản hồi worker p95 16,37 ms và tối đa 94,81 ms. WebSocket lần lượt 8,68 ms, 19,66 ms và 87,49 ms. Ba khung đến DOM muộn và một khung vượt hạn trong lúc chờ hiển thị. Không đủ dữ liệu để quy lỗi riêng cho GPU, hệ điều hành hay trình duyệt. Nên ghi trace lập lịch CPU và Chromium tại các khung vượt hạn nếu cần xác định nguyên nhân sâu hơn. Đo lại cả hai trên máy chuyên dụng trước khi cam kết thời hạn.

## Diễn giải

- Bản cũ theo dõi cả chuỗi trạng thái. Đổi sang “Khung cuối” sau 1,5 giây đã ghi ID 18000 thêm một lần ở cả hai chế độ. Thống kê thô có 32 và 52 khung trễ, max 1.595,62 và 1.557,82 ms. Đối chứng sau khi phân biệt ID có 31 và 51 khung trễ. Replay thiếu 14169, 14170. WebSocket thiếu 12901. Báo cáo cũ được dựng lại từ hai tệp cadence gốc sau lỗi shell cuối lượt.
- Bản A dùng khóa gồm mã luồng, sequence, thời điểm cảm biến và tier, đợi chuyển trạng thái cuối trước khi đóng bài đo. API giữ kết nối khi có dữ liệu, kiểm tra lại quyền mỗi 5 giây, đọc bù từ vòng đệm 8 tệp có cùng mốc xuất bản. React vẽ lần lượt từng khung. C++ dùng SIMD cho bản đồ và tính vận tốc radar. Không trùng hoặc thiếu, nhưng mỗi chế độ còn một khung trễ. Replay 8039 hoàn tất worker ở 61,45 ms và đến DOM ở 67,74 ms. WS 334 hoàn tất worker ở 53,18 ms và đến DOM ở 66,27 ms.
- Bản B dùng lại bộ nhớ tia, hình học xe chỉ khi điểm và độ cao trùng tuyệt đối, gộp phép lọc radar. Replay có hai khung trễ liên tiếp 17050 và 17051. Khung 17050 đến DOM ở 53,31 ms nhưng chờ thêm 147,20 ms. WS có bước nhảy thời gian trên máy chủ hơn 7 giờ trong khi WSL chỉ tiến vài phút, không dùng lượt này làm bằng chứng chạy liên tục.
- Bản C chuyển sang canvas giữ lại bộ đệm ảnh, giải mã chỉ số màu mã hóa theo dãy liên tiếp. Cùng nguồn pixel và hướng với PNG. Giữ PNG cho hồ sơ duyệt, dự báo và dự phòng, cho phép tắt bằng DRONE_CANVAS=0. E2E kiểm tra ID đã vẽ của các bản đồ và so từng byte RGBA của bốn canvas ở khung cuối với bốn PNG. Phép so pixel này chạy sau khi chốt thời gian. Trong lượt 301 khung trước kiểm thử dài, p95 là 33,75 ms, tối đa 50,05 ms và không trễ.

## Bằng chứng

Các thư mục work/drone-soak-IpGmeCzd (cũ), work/drone-soak-Q5eFJdYl (A), work/drone-soak-bfLYdMPt (B) và work/drone-soak-t32p5poX (C) chứa summary.json theo phút, replay.json và ws.json. A–C còn có timeline của worker. Kiểm thử bản C có 238 bài Python/GPU và 16 bài backend đạt, TypeScript và build production thành công. Cặp E2E chạy nhóm drone, gồm đăng nhập, phân quyền, lưu và duyệt bằng chứng, nhận dữ liệu trực tiếp, kiểm tra thời gian. Trạng thái restart chỉ được kiểm tra khi cả nhóm qua.

Để chạy lại trong WSL từ gốc repo với checkpoint, Node và môi trường Python đã cài, dùng lệnh sau. Script chạy cả hai chế độ tuần tự và trả mã khác 0 nếu bất kỳ lượt nào không đạt.

```bash
export PATH="$PWD/.cache/toolchains/node/bin:$PATH"
DRONE_QA_COUNT=18001 bash tools/run_drone_soak.sh
```
