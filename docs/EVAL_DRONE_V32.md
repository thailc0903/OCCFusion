# Pipeline v3.2 · Đánh giá độc lập và độ trễ đầu cuối

## Thiết kế đo

Máy WSL dùng hai CPU logic và RTX 3050 Laptop 4 GiB. Replay chuẩn có 301 tick, 10 Hz, seed 12, không chủ động làm rớt gói. Gói thô được chuẩn bị trước. Thời gian bắt đầu ở lịch phát dự kiến, gồm chờ trễ, giải mã cảm biến, hình học, dự đoán Student v12d single-pass, ba mốc dự báo, ghi JSON, API, proxy Next.js và giải mã ảnh Chromium. Đợi hai lần requestAnimationFrame để đo bảo thủ sau cơ hội vẽ. Không đo thời gian quét màn hình vật lý. Kiểm chứng CPU chạy nền theo mốc nguồn. Không đợi kết quả kiểm chứng của chính khung đó để hiển thị bản đồ.

Bài WebSocket có thêm tiến trình phát riêng và kênh loopback. Replay dùng Teacher có sẵn cho cùng cảnh mô phỏng. WebSocket chạy listener không có Teacher. Các lượt đều dùng thư mục live tạm thời trên filesystem Linux và build production. Độ trễ khi ghi trực tiếp lên ổ Windows hoặc truyền từ UAV qua mạng ngoài có thể khác.

### Kiểm tra lại lần C++ trước

Bằng chứng ở work/drone-qa-po6q0f9j/cadence.json. Hai bài chức năng đã qua, 301/301 khung, 9,995 Hz. Worker trả p95 76,07 ms, tối đa 127,16 ms và 5 khung ≥100 ms. Phép đo cũ trừ đồng hồ wall của Python khỏi timeOrigin + performance.now của trình duyệt, báo p95 1.804,73 ms và 301 khung trễ. Có độ lệch lớn ngay khung đầu. Không có dữ liệu đồng bộ để sửa hồi tố. Không dùng con số đó để tính phần trăm tăng tốc.

Bản đo mới dùng CLOCK_MONOTONIC của Python và Node trong cùng WSL. Trước và sau mỗi lượt, 20 lần đo khứ hồi để ánh xạ performance.now của Chromium, lấy lần có sai số nhỏ nhất. Kiểm tra độ trôi, thứ tự tăng, số khung duy nhất và giới hạn 100 ms. Trường realtime tách biệt với kết quả Playwright. Cờ DRONE_QA_STRICT=1 buộc thất bại nếu thiếu khung, sai tần số quá 0,1 Hz hoặc max cộng sai số và độ trôi ≥100 ms.

### Thay đổi trong bản mới

- Giữ toàn bộ 16 mặt phẳng RGB và dự báo 0,5 / 1,0 / 1,5 s. Hợp nhất cập nhật VRU và chọn lớp bằng Triton cho single-pass, kiểm tra với checkpoint thật.
- Một lượt C++ cho log-odds, suy giảm theo thời gian, vùng khuất và vùng quan sát thêm. Nhánh NumPy vẫn dùng được khi không có g++.
- Dùng lại mask cột trong kiểm chứng, kiểm tra vận tốc thưa đúng thứ tự khi nhiều voxel rơi vào một ô. Không thay đổi ngưỡng cảnh báo.
- PNG bảng màu giữ nguyên giá trị màu và hướng ảnh sau giải mã. Tránh tính SLERP cho thời điểm đã có pose chính xác. WebSocket truyền một message NDJSON mỗi tick và chỉ parse mỗi record một lần.


## Benchmark GPU và E2E Next.js

Các mốc dùng ms. Inference đo lời gọi dự đoán bao gồm cả việc chuẩn bị và dự báo CPU. Xử lý đo trong engine, nhận đo đến lúc DOM cập nhật. Ba cột tiếp theo đo đến lần requestAnimationFrame thứ hai. Trễ tính từ 100 ms, thiếu tính theo ID riêng biệt. Mỗi lượt 301 khung trừ khi ghi khác.

| Lượt | Inference p95 | Xử lý p95 | Nhận p95 | E2E p95 | p99 | Max | Trễ | Thiếu | Hz |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C++ đo lại | 41.69 | 54.77 | 66.51 | 91.11 | 107.11 | 123.61 | 14 | 0 | 10.000 |
| Replay sau ghép kernel | 40.57 | 50.98 | 63.93 | 89.53 | 122.13 | 138.73 | 10 | 0 | 9.995 |
| WS sau ghép kernel | 42.99 | 60.60 | 92.33 | 118.53 | 168.43 | 286.13 | 45 | 0 | 10.017 |
| WS kiểm tra CUDA event, hoãn GC | 42.55 | 51.26 | 67.36 | 93.76 | 125.66 | 126.16 | 7 | 0 | 9.995 |
| WS giữ ấm 1M chu kỳ | 34.52 | 44.17 | 55.40 | 82.70 | 98.50 | 99.50 | 0 | 0 | 10.012 |
| Replay giữ ấm 2M | 12.64 | 30.75 | 43.43 | 74.43 | 90.23 | 91.43 | 0 | 0 | 10.006 |
| WS giữ ấm 2M, 601 | 17.40 | 37.88 | 50.19 | 82.89 | 100.99 | 120.09 | 7 | 0 | 10.000 |
| Replay tối ưu ảnh | 18.03 | 40.02 | 52.91 | 74.11 | 90.51 | 106.71 | 1 | 0 | 10.000 |
| WS TCP_NODELAY, 601 | 19.75 | 39.72 | 54.39 | 87.09 | 104.59 | 105.89 | 8 | 0 | 10.003 |
| Replay SIMD | 18.99 | 41.27 | 53.03 | 78.53 | 95.93 | 112.83 | 1 | 0 | 10.000 |
| WS SIMD, 601 | 12.85 | 27.63 | 42.18 | 65.68 | 81.38 | 98.48 | 0 | 0 | 10.000 |

**Kết quả cuối.** Replay SIMD (80zqjjwh) đủ 301 khung, giảm từ 14 xuống 1 khung trễ so với C++ đo lại. Tick 282 có worker 70,47 ms, DOM khoảng 77 ms, đến lần đo sau vẽ là 112,83 ms. WS SIMD (8q1yddw1) hiển thị 601/601 khung, trễ 0 khung, đạt tiêu chí nghiêm ngặt. Chưa thể đảm bảo mọi khung dưới 100 ms trong các lần chạy lặp lại. So sánh WS cùng 601 khung dùng sffctoln, _qtejg72 và 8q1yddw1. Đường bay thay đổi theo tổng số khung nên không ghép từng tick của lượt 301 với lượt 601. Các kết quả chỉ áp dụng cho mô phỏng cục bộ, chưa kiểm chứng đường truyền UAV thật, UDP, mất gói hay vận hành liên tục 30 phút ở cấu hình này.

Lượt n_7hd0wu trước C++ ghi nhận 12 khung trễ. Khi chạy đối chứng C++ cùng phép đo mới, có 14/301. Ở lượt giữ ấm 2M đầu tiên, replay đạt 0/301. P95 E2E từ 91,11 xuống 74,43 ms, giảm 18,3%. P95 phản hồi worker còn 38,51 ms, tối đa 63,49 ms. Tính cả sai số và độ trôi, trần đo được là 92,15 ms.

Ở lượt đầu sau ghép kernel, các tick 81, 82, 130, 131, 232, 233 cần khoảng 80–86 ms cho riêng dự đoán. Đã chuyển sang kiểm tra CUDA event cách nhau khoảng 0,25 ms, hoãn cyclic GC cho mô phỏng hữu hạn và thêm chế độ DRONE_KEEP_WARM=1. Khi bật, một CUDA stream riêng gửi xung 2 triệu chu kỳ sau mỗi lần chờ 3 ms nếu stream đã rảnh. Không thay nhãn dự đoán, không tăng tần số phát, không nội suy khung. Tính năng này dùng API riêng torch.cuda._sleep, phụ thuộc phiên bản PyTorch. Mặc định tắt để tiết kiệm điện. Khi bật cho listener, xung tiếp tục kể cả khi chờ dữ liệu cho đến khi listener kết thúc.

Thử nghiệm 1 triệu chu kỳ mỗi 4 ms ghi nhận max 99,50 ms, nhưng cộng sai số thành 100,13 ms nên chưa đạt. Hai lượt thử sau dwyvf0ov là _sq5cac3 và sik_ua1z không được dùng để ước lượng tác động của giữ ấm vì chưa xác nhận được luồng phụ hoạt động. Bản cuối kiểm tra luồng phụ và dừng với lỗi nếu luồng này thoát sớm.

Bằng chứng ở work/drone-qa-<mã>/cadence.json. Mã 2nvs8r3j dùng tiền tố cpp-, after- và ws- cho ba dòng đầu. Tiếp theo là dwyvf0ov, bgdp0yb6, tytfvxuo và sffctoln.

Lượt WS 601 khung sau giữ ấm 2M còn trễ 7 khung. Giá trị công suất GPU theo nvidia-smi ở work/drone-strict.csv khi đang chạy replay (21:39:00–21:39:22, 24 mẫu) trung bình 19,42 W, khi chạy WS (21:40:10–21:40:55, 47 mẫu) 19,16 W. Đây là công suất GPU toàn máy trong hai đoạn lấy mẫu. Chưa có phép đo năng lượng tăng thêm trên cùng tải.

Bước tiếp theo dùng lại lưới chiếu, chia mức ảnh xám uint8 bằng dịch bit, đặt TCP_NODELAY cho hai đầu WS. Lượt xd6eylbg còn một khung trễ, tick 26, worker trả sau 68,37 ms, DOM nhận lúc 73,81 ms, đo hiển thị ở 106,71 ms. Lượt _qtejg72 còn 8 khung trễ. Biến động giữa các lượt lớn hơn một số chênh lệch p95 nên không thể quy toàn bộ thay đổi cho một tùy chọn riêng lẻ. Cuối cùng biên dịch C++ theo CPU tại chỗ và yêu cầu SIMD cho vòng lặp 16 tầng, giữ phép cộng đếm nguyên, tắt hợp nhất nhân cộng.

Kiểm thử hồi quy có 224 bài Python và 15 bài backend đạt. TypeScript qua kiểm tra kiểu. Nhóm E2E Drone chạy riêng, cờ nghiêm ngặt làm bài thời gian thất bại khi bất kỳ khung nào vi phạm.

## Sensor Health Ensemble

Chạy 108 suy luận GPU với ba cấu hình CR, CL, CLR trên sáu kịch bản và sáu cảnh nuScenes validation Part 1 ngoài mini_train và mini_val. Mỗi cảnh chọn một cửa sổ đầy đủ theo SHA-256 của token, gồm LiDAR hiện tại, hai sweep quá khứ, sáu camera và năm radar. Cảnh 0038, 0093, 0036, 0015, 0094 và 0014. Chỉ đánh giá lỗi mô phỏng trên dữ liệu gốc thực. Tập này độc lập với mini dùng để chọn cấu hình, chưa xác nhận mọi trọng số thượng nguồn đều chưa thấy các cảnh này. Không điều chỉnh Ensemble theo sáu cảnh.

Bảng ghi mIoU ngữ nghĩa (%), chênh lệch so với frozen theo điểm phần trăm và số cảnh tăng mIoU. Frozen dùng bảng trọng số biết kịch bản. Occ là IoU chiếm dụng nhị phân. Đọc lại logits, đối chiếu ma trận nhầm lẫn và dùng số chưa làm tròn để xếp hạng.

| Kịch bản | v3 | Frozen | v3.1 | Δ mIoU | Δ Occ | Cảnh tăng |
|---|---:|---:|---:|---:|---:|---:|
| clean | 22.3317 | 23.1503 | 23.1499 | -0.0004 | 0.3337 | 2/6 |
| rain_s2 | 17.4080 | 17.9905 | 18.6078 | 0.6173 | 1.6046 | 4/6 |
| rain_s3 | 6.4309 | 6.6421 | 8.9736 | 2.3316 | 11.0937 | 6/6 |
| fog_s2 | 19.7599 | 20.4441 | 21.0548 | 0.6107 | 1.8866 | 5/6 |
| cam_front_drop | 19.0678 | 19.4967 | 19.4933 | -0.0034 | 0.7029 | 3/6 |
| extrinsic_drift_2deg | 20.0294 | 20.2241 | 20.7344 | 0.5103 | 0.5341 | 4/6 |

Trung bình đều sáu kịch bản lần lượt 17.5046, 17.9913, 18.6690%. v3.1 thắng v3 về mIoU 6/6. So với frozen, tăng mIoU 4/6, tăng Occ 6/6. Khi loại từng cảnh, cả bốn mức tăng mIoU vẫn dương. Clean và mất camera trước đổi dấu tùy cảnh, chưa đủ bằng chứng cải thiện. Mưa nặng tăng mạnh nhất nhưng mIoU tuyệt đối vẫn dưới 9%. Cần thêm cảnh trước khi kết luận tổng quát.

Bằng chứng trong work/drone-independent/selection.json, robustness_report.json và verified.json. SHA-256 health_replay.py là 9bf552899e182165a180df48af0ed9071dcafe83dfb428968f1a0fc607c861e4.

## Chạy lại trong WSL

Từ thư mục repo với môi trường rav25, .venv-web và Node của dự án, dữ liệu và checkpoint đã có. Dùng thư mục mới cho benchmark GPU độc lập. Các lần chạy QA nên chạy tuần tự do dùng chung cổng 3018 và 8018.

```bash
export PATH="$PWD/.cache/toolchains/node/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NEXT_TELEMETRY_DISABLED=1
py="$HOME/.venvs/rav25/bin/python"
out="work/drone-independent-$(date +%s)"
"$py" -m tools.benchmark_fusion_robustness --independent --frames 6 --health-v31 --out-dir "$out"
"$py" -m tools.corruption.verify_independent "$out"

export DRONE_KEEP_WARM=1 DRONE_QA_STRICT=1 DRONE_QA_SINGLE=1 DRONE_QA_LIVE=1 DRONE_QA_LOSS=0
DRONE_QA_COUNT=301 .venv-web/bin/python tools/run_next_e2e.py --groups drone
DRONE_QA_COUNT=601 DRONE_QA_PROTOCOL=ws .venv-web/bin/python tools/run_next_e2e.py --groups drone
```

Trong lần đo đã tái sử dụng build production work/next-e2e-9e3tf9j_/frontend bằng --frontend. Lệnh trên build lại. Đối chứng C++ dùng bản sao cục bộ work/drone_cpp31 có thêm timestamp monotonic. Chỉ dùng DRONE_QA_PAIR=1 khi có bản sao này.
