# Drone v3.5 · Độ trễ toàn trình của Replay và WebSocket

**Bản B đạt cả hai lượt 30 phút** ngày 18/12/2026. Tổng cộng 36.002 khung, không trễ, thiếu hay trùng. Kết quả áp dụng cho hai lượt mô phỏng đã đo.

## Phương pháp

Giữ cấu hình của [v3.4 C](EVAL_DRONE_V34.md). Mỗi lượt đo 1.800 giây, 18.001 ID từ 0 tới 18.000, RTX 3050 Laptop 4 GiB, WSL hai CPU logic, Student v12d single-pass, GPU giữ nóng, Next.js production, Chromium Playwright. Hai chế độ chạy tuần tự. Phát lại quỹ đạo 30 giây từ một cảnh nuScenes, nạp trước gói cảm biến, suy luận lại mỗi ID. Không chủ động làm mất gói. Replay dùng prior Teacher cùng cảnh. WebSocket dùng loopback giữa hai tiến trình, không có Teacher.

Đo từ lịch phát 100 ms mỗi khung đến callback requestAnimationFrame thứ hai sau cập nhật bản đồ. Gồm trễ phát, truyền, chuẩn bị cảm biến, suy luận, dự báo, xuất bản, API, proxy, DOM và Canvas. Đây là phép đo trong trình duyệt, chưa gồm quét màn hình vật lý, mạng UAV hay chờ kiểm chứng an toàn bất đồng bộ. So sánh theo từng chế độ. Tải hệ điều hành không được cố định nên chênh lệch giữa hai lượt không chứng minh tác động riêng của từng thay đổi.

Ngưỡng đạt yêu cầu đủ khung đúng thứ tự, không trùng, |Hz − 10| < 0,1, đồng hồ ổn định và max cộng sai số đồng bộ cùng độ trôi dưới 100 ms. Đếm trễ khi độ trễ ≥100 ms. Kiểm tra đủ 4 bản đồ trên từng mẫu và đối chiếu pixel RGBA của khung cuối với PNG. Khi có trace React, báo cáo kiểm tra thêm thứ tự ID commit.

## Kết quả 30 phút mỗi chế độ

| Bản | Luồng | Hz | Hiện | Thiếu | Trùng | Trễ | p95 ms | p99 ms | Max ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v3.4 C | Replay | 10.00012 | 18001 | 0 | 0 | 3 | 33.40 | 36.60 | 139.50 |
| v3.4 C | WebSocket | 10.00024 | 18001 | 0 | 0 | 1 | 35.29 | 43.79 | 115.59 |
| v3.5 A | Replay | 10.00003 | 18001 | 0 | 0 | 7 | 37.88 | 52.98 | 139.48 |
| v3.5 A | WebSocket | 10.00004 | 18001 | 0 | 0 | 2 | 35.03 | 41.93 | 166.73 |
| v3.5 B | Replay | 10.00006 | 18001 | 0 | 0 | 0 | 33.09 | 34.99 | 67.69 |
| v3.5 B | WebSocket | 10.00012 | 18001 | 0 | 0 | 0 | 34.42 | 39.62 | 87.32 |

So với v3.4 C, độ trễ lớn nhất giảm 71,81 ms ở Replay và 28,27 ms ở WebSocket. Cộng biên đồng bộ đồng hồ, mức cao nhất là 68,28 và 87,96 ms. Cả 60 cửa sổ một phút đều đủ khung. Không có mẫu nằm trong vùng bất định quanh 100 ms.

| ID từng trễ | v3.4 C (ms) | v3.5 B (ms) |
|---|---:|---:|
| Replay 14405 | 106.80 | 29.09 |
| Replay 14419 | 139.50 | 28.99 |
| Replay 14512 | 113.10 | 28.79 |
| WebSocket 13477 | 115.59 | 26.62 |

### Phân rã p95 bản B, tính bằng ms

| Mốc hoặc thời lượng | Replay | WebSocket |
|---|---:|---:|
| Từ lịch phát tới lúc worker bắt đầu | 0.29 | 1.97 |
| Suy luận | 8.50 | 8.54 |
| Từ lịch phát tới khi worker xuất bản | 16.04 | 17.16 |
| Từ xuất bản tới khi React bắt đầu | 1.94 | 2.17 |
| React và Canvas trong flushSync | 1.00 | 1.10 |
| Từ lịch phát tới khi quan sát DOM | 18.49 | 19.82 |
| Từ lịch phát tới lần vẽ đo được | 33.09 | 34.42 |

Các mốc thời gian có phần chồng lấp và p95 có thể thuộc các khung khác nhau, nên không cộng các hàng. Khung Replay chậm nhất là 17324, worker xong lúc 49,23 ms, DOM lúc 52,59 ms. Khung WebSocket chậm nhất là 15371, worker xong lúc 70,68 ms, DOM lúc 79,92 ms.

## Phân tích lượt A

Next.js tái sử dụng context Canvas, ImageData và bảng màu, giải mã RLE vào bộ đệm có sẵn, bỏ thao tác vẽ lại mặt phẳng có nội dung y hệt nhưng vẫn cập nhật ID. Khi mất context có ảnh PNG dự phòng. Giảm số timer và promise ở luồng trực tiếp. Backend đọc theo kích thước tệp và tái sử dụng JSON một dòng đã kiểm tra. Trace chỉ bật khi đo.

Ở lượt A, các ID Replay 14405, 14419, 14512 từng trễ nay mất 23,38 / 23,28 / 22,88 ms. ID WebSocket 13477 mất 22,13 ms. Các lần trễ mới xuất hiện ở vị trí khác. Lượt A tăng từ 4 lên 9 khung trễ. Không thể coi việc cải thiện bốn ID cũ là đạt yêu cầu.

| Luồng | ID | Worker xong | DOM nhận thay đổi | Riêng React và Canvas | Toàn trình (ms) |
|---|---:|---:|---:|---:|---:|
| Replay | 3280 | 86.93 | 97.58 | 2.80 | 102.58 |
| Replay | 3281 | 88.42 | 93.98 | 1.30 | 102.38 |
| Replay | 3337 | 80.70 | 87.78 | 1.20 | 102.58 |
| Replay | 8749 | 98.75 | 104.58 | 2.00 | 113.58 |
| Replay | 14788 | 92.54 | 101.18 | 3.00 | 107.48 |
| Replay | 14789 | 128.44 | 136.68 | 1.40 | 139.48 |
| Replay | 14790 | 76.41 | 81.88 | 1.00 | 107.38 |
| WebSocket | 11133 | 139.38 | 151.73 | 3.50 | 166.73 |
| WebSocket | 11134 | 122.45 | 126.33 | 1.10 | 131.83 |

Worker và DOM là mốc tính từ lịch phát. Cột React là thời lượng flushSync gồm cả putImageData, nằm trong mốc DOM. Ba khung quá hạn tại worker, hai khung vượt hạn trước khi quan sát DOM và bốn khung vượt khi đợi trình duyệt vẽ. Sau 14789 và 11133, worker bắt đầu khung kế tiếp muộn 33,89 và 44,00 ms. Dữ liệu chưa tách được nguyên nhân hệ điều hành, phần cứng và tranh chấp CPU.

## Thay đổi lượt B

Chuyển bước cộng dồn điểm LiDAR, radar và tính điểm nhất quán Doppler sang C++, giữ bộ lọc OpenCV và thứ tự cộng. Dùng RGB trực tiếp khi chuyển xám, tránh sao chép ảnh đảo kênh. Cô lập vùng cập nhật chỉ số và gợi ý trình duyệt tạo lớp riêng cho Canvas. Không thay checkpoint, lịch phát hoặc bỏ khung chậm.

Kiểm thử so sánh từng ô ba bản đồ với Python cho 0, 1, 900, 4.000 điểm, gồm biên lưới và nhiều điểm trùng ô. Đo riêng 120 vòng trên cùng dữ liệu tổng hợp 900 điểm LiDAR, 200 radar, không gồm camera. Trung vị từ 2,589 xuống 1,508 ms và p95 từ 2,783 xuống 1,611 ms. Đây là phép đo riêng trên CPU. Bộ test Python có 239 ca đạt.

## Dữ liệu kiểm tra

- Bản B qua TypeScript, Next.js production build, 239 kiểm thử Python, 18 kiểm thử backend và 2 bài Playwright ở mỗi chế độ. Kiểm tra ngắn Replay 301 khung đạt max 40,73 ms, tách riêng với lượt 30 phút. Cả hai lượt dài khớp pixel 4 bản đồ khung cuối.
- v3.5 B trong `work/drone-soak-Z9aTOf7i/summary.json` cùng các tệp cadence, timeline và render. Log gốc tại `work/drone-qa-6k3em94d` và `work/drone-qa-fio6l95g`.
- v3.4 C trong `work/drone-soak-t32p5poX`.
- v3.5 A trong `work/drone-soak-fIfXAMm2`, trace trình duyệt trong `work/drone-qa-rtkqsztp` và `work/drone-qa-a_nus3ks`.
- Chạy lại bằng `DRONE_QA_COUNT=18001 bash tools/run_drone_soak.sh` trong WSL ở gốc repo với Node và môi trường Python đã cấu hình. Script giữ kết quả cả hai lượt và trả mã 1 nếu vi phạm ngưỡng.
