# Pipeline v4 · Nhật ký triển khai và kiểm chứng

Ngày 18/12/2026. Đối chiếu [thiết kế v4](ARCHITECTURE_PIPELINE_V4.md) và [kết quả vận hành cũ](../architecture_pipeline.md). Các nhánh mới là thử nghiệm, mặc định vẫn dùng v3.5 và v12d. Các báo cáo chỉ dùng cho phân tích. Mọi bước duyệt thực hiện trên bản lưu SHA-256 tại /drone-live. Không điều khiển xe hay UAV.

## Đối chứng v3.5

Kiểm tra lại các mốc thời gian, ID, số bản đồ, commit React và worker từ tệp gốc. Không sử dụng các số liệu này để chứng nhận v4.

| Lượt cũ, 18.001 mốc mỗi lượt | Max ms | Trễ | Kết quả |
|---|---:|---:|---|
| Replay B | 67,69 | 0 | Đạt |
| WebSocket B | 87,32 | 0 | Đạt |
| UDP D với tải ưu tiên thấp | 77,61 | 0 | Đạt |
| WebSocket D với tải ưu tiên thấp | 74,34 | 0 | Đạt |

Hai thư mục bằng chứng là `work/drone-soak-Z9aTOf7i` và `work/drone-soak-LEnSZczf`. 292 kiểm thử Python và 19 kiểm thử backend đạt sau thay đổi. Cảnh báo phụ thuộc vẫn còn. TypeScript và Next.js production build đạt.

## v4-1 · Sensor Health

Trên 17 mẫu độc lập theo cảnh trong 23 mẫu Part-1, cùng logit CR, CL, CLR. Chỉ số mIoU theo %. Đọc lại kết quả Frozen/v3.1 sau khi đối chiếu token, nhóm và tái lập v3.3. Không dùng tên kịch bản để đặt trọng số.

| Điều kiện | Frozen | v3.1 | v3.3 | v4 |
|---|---:|---:|---:|---:|
| Sạch | 28,114 | 28,178 | 28,226 | 28,270 |
| Mưa 2 | 22,938 | 23,208 | 23,260 | 23,229 |
| Mưa 3 | 11,763 | 13,702 | 14,043 | 13,995 |
| Sương 2 | 25,258 | 25,607 | 25,576 | 25,511 |
| Mất camera trước | 21,573 | 21,504 | 21,618 | 21,640 |
| Lệch 2° | 24,653 | 25,040 | 25,105 | 25,133 |

V4 thắng Frozen 6/6 và v3.3 3/6. Thử nghiệm đầu chỉ làm mượt chất lượng theo vùng có giảm điểm, lưu riêng trong `sector-only.json`. Bản sau có điều chỉnh xung đột theo JSD ba chuyên gia. Đã xem kết quả nhiều lần trên cùng tập, cần tập mới để xác nhận. Điểm tăng nhỏ ở một số điều kiện. Chi phí gộp CUDA có sao chép dữ liệu và khởi động, không dùng kết quả này để khẳng định 10 Hz.

Cache Part-1 không có đủ lịch sử liên tục và trạng thái riêng từng camera. Bộ chia 6 hướng và 4 khoảng cách sử dụng chất lượng BEV, cổng trạng thái camera theo góc được kiểm thử riêng. Không gán tình trạng hỏng từ nhãn. Chấm riêng 26 cửa sổ nuScenes mini qua log-odds 17 lớp xấp xỉ từ top-1 và xác suất lớn nhất. Dùng SE(3) và radar để bù chuyển động. Một khung 23,1091%, ba khung 23,4228%, cộng riêng prior trễ 23,1091%. Đây là thử nghiệm trên cache, chưa có Teacher trực tiếp trên UAV.

## v4-2 · Drone

- Bốn kênh R−G, B−(R+G)/2, độ lệch màu theo chiều cao và góc tới kết hợp độ cao. Học bốn hệ số bằng 16 góc nhìn mô phỏng một mẫu Teacher. Đối chiếu CUDA 32 khung ở cùng cảnh. Khi cổng và residual bằng 0, nhãn và ba lưới tương lai khớp tuyệt đối. Khi bật hệ số đã học có 45.201 voxel đổi nhãn. Chưa có GT độc lập góc nhìn UAV để kết luận độ chính xác.
- Trung vị predict trên 32 khung lần lượt 7,53 ms gốc, 8,16 ms khi kiểm tra cổng và GRU bằng 0, 7,87 ms khi bật hệ số đã học. Chênh trung vị của adapter khoảng 0,34 ms, p95 tăng từ 8,15 lên 8,92 ms.
- Scene-0103 gồm 40 mẫu thật, đưa về LiDAR đầu tiên. Drone mô phỏng dùng mẫu quá khứ gần nhất ở 10 Hz. Lượt thử cũ mất LiDAR ở 75/191 khung khi xe rời vùng bay. Sau khi dịch quỹ đạo cùng xe và dùng rolling grid, 198/198 khung có đủ nguồn, p95 worker 54,29 ms, max 76,99 ms. Đây là thời gian worker. Đầu vào 10 Hz lặp lại cảm biến, không phải 10 quan sát thật mới mỗi giây.
- Lưới dịch tâm theo bước 0,5 m. Đổi chỉ số tâm O(1), xóa dải biên theo diện tích thay đổi. Tạo view và commit còn sao chép toàn lưới để tương thích C++. Ring mmap 8 slot dùng kèm journal, kiểm tra mtime và CRC32, có fallback. Đường truyền JSON vẫn sao chép dữ liệu.
- UDP chia gói 1.200 byte, XYZ int16 cm trong miền biểu diễn, trường phụ float32. XOR ngang và chéo dùng parity tick trước. Burst chuyển tốt → xấu 0,004 và xấu → tốt 0,4. Bản 4 lane trượt scan 91, bản 12 lane đạt 101/101 khung khi rớt 52/6.719 datagram. Marker cuối được bảo vệ trong mô phỏng. Không tạo khung giả khi không phục hồi được. Chưa kiểm chứng đảo thứ tự, mất marker hay mạng vô tuyến. Bộ đệm pose có ngoại suy gyro và vận tốc ngắn khi còn dữ liệu. Mất nguyên scan được ghi nhận.

### E2E Next.js bản v4

Chạy ngắn 301 khung mỗi lượt trên Chromium production, Student single-pass, CUDA Graph, hệ số màu đã học, chốt 3G, IPC và OEM. Dùng nguồn mô phỏng một cảnh không Teacher. Không bật matcher hay rolling trong bài E2E này. Mỗi lượt có test đăng nhập, đóng băng, kiểm tra bảng OEM và phê duyệt bằng tài khoản reviewer. Không chạy lại soak v4 30 phút.

| Lượt | Hz | p95 ms | Max ms | Trễ |
|---|---:|---:|---:|---:|
| UDP đồng thời test và hiệu chuẩn, cổng màu bằng 0 | 10,038 | 77,42 | 153,52 | 4 |
| UDP tách tải | 10,009 | 39,11 | 72,71 | 0 |
| WS trước tối ưu | 10,007 | 48,25 | 65,85 | 0 |
| UDP lặp trước tối ưu | 10,006 | 73,25 | 106,45 | 1 |
| UDP sau tối ưu | 10,006 | 54,05 | 71,75 | 0 |
| WS sau tối ưu | 10,006 | 34,63 | 51,13 | 0 |

Lượt cuối UDP mất 174/20.021 gói nhỏ trong mô phỏng burst, WebSocket loopback không chèn lỗi. Cả hai đủ 301 ID. Kiểm tra pixel PNG cuối và luồng duyệt đều đạt. Đã chuyển đóng gói XYZ cm sang lúc nạp trước, chỉ tính parity và giải mã trong cửa sổ đo, tránh kiểm tra CRC hai lần và dùng bảng tra JSD nhị phân. Thay đổi ranh giới đo phần đóng gói và tải hệ thống có thể ảnh hưởng so sánh. Log cuối ở `work/drone-qa-xkqg3nk_` và `work/drone-qa-_qw7qgsj`.

## v4-3 · Chuyển động

81 khung mini, 26 cửa sổ có 3 mốc tương lai, 312 sự kiện dịch ngang. Giữ nhãn v12d. Đối chứng kiểm tra trường flow tái tạo trùng số đo đã lưu.

| Nhánh | EPE m/s | ADE m | FDE m | FN ưu tiên | FP ưu tiên |
|---|---:|---:|---:|---:|---:|
| v12d | 0,5291 | 0,4906 | 0,7299 | 23 | 13 |
| Dual sigma | 0,5291 | 0,4906 | 0,7299 | 22 | 13 |
| V4 tiếp tuyến và dual | 0,5702 | 0,5787 | 0,8643 | 20 | 15 |

Giữ v12d làm mặc định, ưu tiên Dual khi cần kiểm chứng cảnh báo. V4 đối sánh thành phần liên thông bằng Hungarian, Kalman trên tọa độ thế giới, cổng theo tốc độ và CTRV xuất 401 dự báo Gaussian. p95 đối sánh Python 12,05 ms. Chưa đạt mục tiêu dưới 2 ms. C++ nhận vector tốc độ 2D, Gaussian xuất riêng. Micro-ConvGRU trên 48 kênh có đầu ra khởi tạo 0, chưa có trọng số residual được huấn luyện. Kết quả trong bảng không dùng GRU. Trong luồng Drone, nhánh hẹp chỉ báo số ô nhân chứng, đánh giá hợp cảnh báo được thực hiện offline.

## v4-4 · Offline video

OpenCV, điểm LK thuận nghịch, Essential RANSAC, tỷ lệ trung vị trên điểm phía dưới, PnP dự phòng và làm mượt chuỗi vị trí. Hiệu chỉnh K cho 320×180 từ CAM_FRONT trên scene-0103. Không dùng ego_pose để chạy VO. Chấm ATE và RPE tịnh tiến sau khi cố định tư thế đầu, không căn chỉnh lại tỷ lệ bằng GT.

| Số khung | Nhánh | Cặp cập nhật | ATE m | RPE m | IoU frustum cuối |
|---|---|---:|---:|---:|---:|
| 16 | v3 chạy lại | 6/15 | 26,47 | 3,19 | Không có giao |
| 16 | v4 | 13/15 | 18,11 | 2,22 | Không có giao |
| 6 | v3 chạy lại | 3/5 | 7,60 | 2,84 | 2,418% |
| 6 | v4 | 5/5 | 4,00 | 1,35 | 1,972% |

Ở khung 16 không còn voxel hợp lệ trong giao giữa vùng nhìn và bản đồ neo ban đầu. Chấm thêm đoạn 6 khung cùng 19.863 voxel GT hợp lệ. Sai số quỹ đạo giảm nhưng IoU giảm. Chưa nên dùng làm nhãn chuẩn. Không so với số PnP lịch sử dùng cấu hình khác. Các trọng số ngoài chưa được tải hay chạy. Script tùy chọn tải [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/tree/main) và [SegFormer-B0 Cityscapes](https://huggingface.co/nvidia/segformer-b0-finetuned-cityscapes-1024-1024/tree/main), lưu revision và dùng virtualenv CPU riêng. Hai bộ trọng số khoảng 114 MB, chưa tính thư viện. Ánh xạ Cityscapes sang lớp occupancy là xấp xỉ.

## v4-5 · Rủi ro và kiểm duyệt

Điểm CRC dùng xác suất occupancy lưu và prior động học, không thay đổi nhãn gốc hoặc phát cảnh báo điều khiển. 8 cảnh calibration, tối đa 3 cửa sổ mỗi cảnh. 26 cửa sổ validation thuộc 2 cảnh khác. Mục tiêu rủi ro bỏ sót 0,2 cho từng mốc riêng. Lần đầu lưới ngưỡng 0,01 chỉ chọn được 0 và FPR 100%. Thêm điểm lân cận hình học cho vùng dự đoán trống cùng lưới ngưỡng mịn. Đã xem tập validation trước khi sửa, cần kiểm chứng độc lập mới. Tỷ lệ theo voxel khác số cảnh báo FP/FN sự kiện.

| Giây | Ngưỡng | Bỏ sót trước → sau | Dương giả trước → sau |
|---|---:|---:|---:|
| 0 | 0,02 | 39,57% → 14,10% | 2,84% → 20,28% |
| 0,5 | 0,06 | 39,83% → 15,67% | 3,28% → 15,26% |
| 1,0 | 0,06 | 39,82% → 15,29% | 3,49% → 16,03% |
| 1,5 | 0,06 | 39,86% → 15,21% | 3,64% → 16,69% |

Chốt 3G so sánh vùng vật thể đã căn chỉnh, loại biên và vùng không quan sát được. JSD liên tầng dùng proxy nhị phân. Báo cáo OEM dùng số loại cảm biến thay chi phí, mIoU, IoU, mức giảm theo điều kiện, độ trễ và VRAM có số đo. Không gán mAP, ΔRisk hay ADE/FDE cho cấu hình chưa có phép đo ghép cặp. Chỉ hiển thị ADE/FDE theo thí nghiệm Urban. Lưu cùng hồ sơ bằng DRONE_V4_REVIEW=1. Có thể nạp danh sách nhận định JSON tại `work/v4/claims/<sha256-của-live.json>.json` với guard, us, count, hypothesis. Chỉ xác nhận quan sát trùng cờ, thời điểm và số đếm. Nhận định nguyên nhân vẫn là giả thuyết. Không gửi ảnh hay dữ liệu ra dịch vụ VLM.

## Tái lập trong WSL

Các kết quả nằm trong `work/v4`. Dùng dữ liệu và checkpoint có sẵn trong repo. Chạy tuần tự để tránh tranh GPU.

```bash
cd "/mnt/d/New folder/OCCFusion"
for step in test health train dynamic flow video review udp ws; do
  bash tools/run_v4_eval.sh "$step" || break
done
```

Để chạy video có sẵn, thay K, chiều cao và FPS theo camera. Độ sâu tương đối dương và nhãn uint8 0–16 có dạng N×180×320, nạp bằng --depth và --labels. Ví dụ dùng K minh họa.

```bash
"$HOME/.venvs/rav25/bin/python" -m tools.video_offline.metric_v4 --video input.mp4 --height 1.5 --fps 30 --intrinsics 250 250 160 90
bash tools/fetch_video_v4.sh
.venv-video-v4/bin/python -m tools.video_offline.metric_v4 --video input.mp4 --height 1.5 --fps 30 --intrinsics 250 250 160 90 --models work/v4/models --out-dir work/v4/video-models
```
