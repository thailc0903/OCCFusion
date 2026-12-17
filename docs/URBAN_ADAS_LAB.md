# Urban ADAS Lab · BEV và occupancy 4D cho kỹ sư

**Mục tiêu** là xem mô hình dự đoán gì, bằng chứng cảm biến có ủng hộ dự đoán đó hay không và nên kiểm tra lại đoạn dữ liệu nào. Bộ công cụ chạy trên bản ghi, không gửi tín hiệu đến xe. Có hai cách xem, gồm bản HTML chỉ đọc và trang Next.js có đăng nhập, ghi chú và kiểm duyệt. Báo cáo lab luôn đặt `downstream_allowed=false`. Quyết định duyệt chỉ áp dụng cho phân tích cục bộ.

## Theo dõi suy luận GPU trong Next.js

Chạy từ gốc dự án trong WSL sau khi build giao diện. Tài khoản Engineer mở trang Urban Lab và nhấn **Theo dõi GPU**. Mỗi yêu cầu chỉ gia hạn một phiên phát dùng chung. Worker sẽ chờ nếu GPU đang bận. Sau khi mất tín hiệu gia hạn khoảng 12 giây, worker kết thúc vòng phát và giải phóng GPU. API chỉ trả ảnh được tạo trong 1,5 giây gần nhất. Reviewer xem bản báo cáo đã gửi duyệt.

~~~bash
VIEWER_LAB_REPLAY=1 URBAN_CUDA_GRAPH=1 bash tools/run_web_viewer.sh
~~~

Mặc định dùng `work/lab-next2/rot.pt`, dịch logit lớp trống +0,60 và lớp động +0,35. Lọc radar kết hợp hai lân cận 7 × 7 và 11 × 11. Đặt `URBAN_CHECKPOINT` để chọn trọng số khác. Muốn dùng cấu hình gốc, đặt thêm `URBAN_HISTORY=0 URBAN_MIRROR=0 URBAN_FREE_BIAS=0 URBAN_DYNAMIC_BIAS=0 URBAN_ROBUST_RADAR=0 URBAN_CONSENSUS=0`. Nếu chưa có checkpoint mới, chạy `bash tools/run_student_eval.sh` và dùng đường dẫn được in ra. Script cần checkpoint 96 epoch, đặc trưng train và manifest OCCFusion cục bộ. Đặt `STREAM_BASE` và `STREAM_FEATURES` khi đổi thư mục.

Nguồn là các gói nuScenes ghi ở 2 Hz, phát lặp lại với nhịp mục tiêu 10 Hz. Mặc định worker Next.js giải mã từng gói độc lập và nạp các lưới đầu vào vào RAM trước khi phát. Đặt `URBAN_PREDECODE=0` để giải mã trong vòng lặp. Cả hai cách đều chạy mô hình CUDA và dự báo lại trên từng frame. Benchmark streaming CLI tiếp tục tính cả thời gian giải mã.

Worker chuyển cặp ảnh BEV hiện tại và +1,5 giây qua tệp thay thế nguyên tử trong thư mục tạm riêng, giữ tối đa bốn frame trước. API chờ tối đa 250 ms khi chưa có ảnh mới. Trang gia hạn phiên độc lập, cập nhật cùng lúc hai ảnh PNG với chế độ giải mã đồng bộ. Worker bỏ gói đã muộn một chu kỳ và tính gói đó vào số trễ hạn. Khi bật CUDA Graph và giải mã trước, 81 lưới đầu vào FP16 chiếm thêm khoảng 148 MiB trên GPU. Mô hình chạy lại từng frame và chỉ dựng mốc tương lai cuối để hiển thị.

Mặc định worker dùng `URBAN_HISTORY=2 URBAN_MIRROR=1` để ghép thêm tối đa hai lượt quét LiDAR trước đó và gộp logit với dự đoán phản chiếu. Dùng `URBAN_HISTORY=0 URBAN_MIRROR=0` để quay về một lượt quét. Có thể chọn từ 0 đến 3 lượt trước, mọi lượt đều phải nằm trong 150 ms. Bù chuyển động dựa vào ego pose, vật thể chuyển động nhanh vẫn có thể bị kéo dài.

### Tái tạo phép đo 17/12

Trình duyệt đọc từng cặp ảnh từ `GET /api/urban-lab/live/stream` theo NDJSON. Mỗi kết nối kéo dài khoảng bốn giây rồi kiểm tra lại quyền Engineer. Tắt nén trên luồng này để tránh giữ nhiều frame trong bộ đệm. Endpoint `GET /api/urban-lab/live` vẫn hỗ trợ từng frame. POST gia hạn yêu cầu CSRF như trước.

Từ thư mục gốc trong WSL, chọn một thư mục đầu ra mới. Đánh giá chéo cần cache feature của 323 frame mini_train. Lệnh cuối dùng app riêng cho QA, yêu cầu đăng nhập và kiểm tra quyền qua tài khoản thử nghiệm tự cấp.

~~~bash
py="$HOME/.venvs/rav25/bin/python"
out=$(mktemp -d work/check-XXXXXX)
features=work/stream-eval-yAMInw/features
"$py" -m tools.urban_lab.stream_model --paced --forecast --cuda-graph --robust-radar --consensus --checkpoint work/lab-next2/rot.pt --free-bias .6 --dynamic-bias .35 --history 2 --mirror --out "$out/stream"
"$py" -m tools.urban_lab.scene_eval --features "$features" --out "$out/cv"
"$py" -m tools.urban_lab.scene_eval --features "$features" --out "$out/cv" --replay
VIEWER_TEST_LIVE=1 VIEWER_LONG_REPLAY=1 URBAN_HISTORY=2 URBAN_MIRROR=1 .venv-web/bin/python tools/run_next_e2e.py --groups urban
~~~

Kiểm tra khi GPU trống bằng `VIEWER_TEST_LIVE=1 .venv-web/bin/python tools/run_next_e2e.py --groups urban`. Chromium đếm 101 cặp ảnh có số thứ tự liên tiếp. 100 khoảng phải dài tổng cộng 10 giây với sai lệch dưới 100 ms, từng khoảng ngắn hơn 200 ms. Đây là kiểm thử phát lại trong phòng lab. [Báo cáo so sánh](EVAL_FUSION_2026-12-16.md) trình bày riêng phép đo trên GPU và trình duyệt.

Với video đã khử méo, có thể thêm `--calibration rig.json` vào lệnh video. JSON cần `K_320x180` là ma trận nội tại 3 × 3 sau resize và `ground_from_camera_m` là biến đổi cứng 4 × 4 từ hệ camera sang hệ có z hướng lên, độ dài theo mét. Tệp `ground_xy_m.npy` chỉ cho vị trí giao tia với mặt đất phẳng trong bán kính 50 m. Giá trị NaN biểu thị tia không hợp lệ. Không dùng kết quả này làm độ sâu của vật thể bên trên mặt đường.

Dữ liệu tracking thuộc báo cáo offline. Kalman và ghép cặp Hungarian xử lý box CenterPoint theo thời gian trong tọa độ toàn cục, đặt lại ID theo scene và tách rõ dự báo khi mất quan sát. Bộ lọc thận trọng giữ các lớp dễ tổn thương và bằng chứng có hỗ trợ. Cảnh báo gốc và mức ưu tiên cũ vẫn có thể đối chiếu. Mọi trạng thái là chẩn đoán trên bản ghi.

## Chạy lại

Chạy trong WSL tại thư mục gốc, dùng môi trường có PyTorch, NumPy, OpenCV và Pillow của dự án. Cần các cache, checkpoint, manifest và bản ghi ngoài Git đã liệt kê trong [hướng dẫn kiểm thử](TEST_AND_EVAL.md). Mặc định dùng CPU để không chiếm GPU. Lệnh thứ hai là lựa chọn thay thế khi có clip cục bộ và GPU trống.

~~~bash
bash tools/run_urban_lab.sh
URBAN_DEVICE=cuda:0 bash tools/run_urban_lab.sh /duong/dan/video.mp4
~~~

Đọc đường dẫn `Review` ở cuối lệnh. Với tham số video, clip chỉ thay phần xử lý ảnh trong tab video. Các cửa sổ đa cảm biến vẫn lấy từ nuScenes. Không ghép video bất kỳ với LiDAR và radar của scene khác. Đặt `URBAN_STRESS` tới `robustness_report.json` của lần đo muốn so sánh. Mặc định dùng ma trận đã lưu trong `work/stress_test/fusion_robustness_v1/`.

### Duyệt trong Next.js

Khi đã có bản build và dữ liệu, chạy `bash tools/run_web_viewer.sh` và mở [Urban ADAS Lab](http://localhost:3000/urban-lab). Để tạo một phiên bản mới trong WSL, chạy các lệnh dưới đây từ gốc repo. Với checkout mới, chuẩn bị môi trường theo README trước.

~~~bash
export PATH="$PWD/.cache/toolchains/node/bin:$PATH"
VIEWER_API_ORIGIN=http://127.0.0.1:8000 npm --prefix web/frontend run build
URBAN_PUBLISH=1 bash tools/run_urban_lab.sh /duong/dan/clip.mp4
bash tools/run_web_viewer.sh
~~~

`URBAN_PUBLISH=1` ghi bản JSON cục bộ vào `work/urban_lab`, không gửi dữ liệu ra mạng. Đặt cùng biến `VIEWER_URBAN_LAB_ROOT` bằng đường dẫn tuyệt đối khi dùng thư mục khác. Có thể truyền `URBAN_STREAM` trỏ đến `stream4d/stream.json` để bổ sung kết quả mô hình nhẹ và `URBAN_STRESS` trỏ đến ma trận stress mới. Trình tạo kiểm tra SHA-256 của các NPZ và chỉ đóng gói ảnh bản đồ, vector, số liệu, bản đồ chuyển động video và định danh dữ liệu.

Engineer đăng ký bản nháp, thêm nhận xét rồi gửi duyệt. Reviewer chỉ xem được bản đã gửi, có thể duyệt, yêu cầu sửa hoặc từ chối. API `/api/urban-lab` trả bản hiện hành hoặc bản có `?fingerprint=<SHA-256>`. Đường dẫn lưu phiên bản đặt ở cuối trang. Khi thay dữ liệu, bản mới có định danh riêng. Trạng thái duyệt được lưu ở SQLite, kèm bản kê phiên bản và lịch sử. Dù đã duyệt, lab không cấp quyền xuất qua API. Worker GPU không cần chạy khi xem.

### Huấn luyện và đo nhánh CUDA

`bash tools/run_stream_benchmark.sh` tạo thư mục kết quả mới. Lệnh dựng đặc trưng từ 323 frame mini_train, huấn luyện hai lượt 24 và 96 epoch, đo 81 frame mini_val rồi so sánh ba lượt OCCFusion FP16. Dùng lệnh sau để chỉ phát lại với trọng số có sẵn.

~~~bash
py="$HOME/.venvs/rav25/bin/python"
flock -w 14400 work/inference-worker/gpu.lock "$py" -m tools.urban_lab.stream_model \
  --checkpoint work/after-R9XmRA/long.pt --paced --forecast \
  --out "work/stream-check-$(date +%s)"
~~~

Mỗi nhịp nhận gói byte LiDAR, JPEG và radar chưa giải mã trong RAM. Dùng tối đa 6 camera và 5 radar có thời điểm không muộn hơn LiDAR và tuổi tối đa 150 ms. Kênh thiếu được biểu diễn bằng mask và tỷ lệ radar hiện có. Lưới đầu vào chứa 16 tầng LiDAR, cường độ, khoảng cách, Doppler đã bù chuyển động, ảnh xám chiếu lên mặt phẳng z = 0 và chỉ dấu quan sát. Đầu ra có 17 lớp trên 200 × 200 × 16 voxel. Dùng tích chập 2D đa tỉ lệ, gộp BatchNorm, channels-last và FP16.

Với `--forecast`, mỗi voxel động nhận vận tốc trung bình từ các radar trong vùng 7 × 7 ô, giữ nguyên vị trí nếu thiếu bằng chứng. Dự báo vận tốc không đổi ở 0,5, 1 và 1,5 giây trong hệ tọa độ anchor. Bước này có thể gán lẫn vận tốc khi nhiều đối tượng ở gần nhau. Chưa kết hợp ConvGRU, hiệu chuẩn và kiểm chứng camera của nhánh đầy đủ vào vòng lặp nhanh. Nhịp mô phỏng 10 Hz không làm thay đổi khoảng thời gian lấy mẫu thật của nuScenes. Đếm trễ từ thời điểm dự kiến nhận gói đến khi có nhãn và flow trên CPU. Thời gian khởi tạo, nạp gói, đánh giá GT và ghi file đo riêng hoặc nằm ngoài vòng lặp.

Với OCCFusion, `--reference` giữ cách đóng gói voxel gốc và giảm logits trên CPU. Chế độ tối ưu gom điểm ổn định, giữ 35 điểm đầu rồi tính trung bình, chia nhỏ bước chiếu và tạo CSR trực tiếp. Cache theo rig cố định chỉ dùng để đo cùng điều kiện cũ. Thêm `--exact` để cập nhật theo ma trận lidar2img mỗi frame. Stress test dùng ma trận từng frame kể cả khi mô phỏng trôi cảm biến.

### Khởi tạo nhanh video online

Dùng lệnh sau để phát lại theo nhịp 10 Hz trong WSL mà không tải mô hình CUDA hoặc chạy các bước offline. Thay đường dẫn bằng clip có sẵn. Mặc định chỉ đọc 32 frame, có thể tăng bằng `--max-frames`.

~~~bash
"$HOME/.venvs/rav25/bin/python" -m tools.urban_lab.video --mode online \
  --video /duong/dan/video.mp4 --replay-hz 10 --max-frames 300 \
  --out "work/stream-$(date +%s)"
~~~

Một dòng JSON được in sau mỗi frame. Nhịp phát mô phỏng thời điểm cấp dữ liệu. Tính chuyển động vẫn dùng thời gian của clip theo FPS khai báo. Nếu xử lý chậm, bộ phát giữ frame và tính độ trễ cộng dồn. `schedule.missed` đếm số lần kết quả chưa có sau một chu kỳ. Bỏ `--replay-hz` để chạy nhanh nhất có thể. Có thể tích hợp `VideoStream.update(rgb, seconds)` với nguồn frame của trình mô phỏng. Chỉ lưu thống kê và chuyển động ảnh, không lưu video trong chế độ online.

### Chạy từng phần

~~~bash
py="$HOME/.venvs/rav25/bin/python"
out=$(mktemp -d "$PWD/work/urban-XXXXXX")
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
"$py" -m tools.urban_lab.preview --out "$out/preview"
"$py" -m tools.urban_lab.video --mode online --video /duong/dan/clip.mp4 --max-frames 300 --out "$out/video-online"
"$py" -m tools.urban_lab.video --mode offline --video /duong/dan/clip.mp4 --max-frames 300 --out "$out/video-offline"
"$py" -m tools.urban_lab.experiment --device cpu --out "$out/urban"
"$py" -m tools.urban_lab.audit "$out/urban"
"$py" -m tools.mining.hard_case_miner --no-vlm --top-k 5 --safety-report "$out/urban/report.json" --out-dir "$out/urban-mining"
"$py" -m tools.urban_lab.view --lab "$out/urban" --video "$out/video-offline" --preview "$out/preview" --stress work/stress_test/fusion_robustness_v1/robustness_report.json --out "$out/review.html"
RAV25_LAB_OUTPUT="$out" "$py" -m pytest -q evals/urban
~~~

Để đối chiếu hai thiết bị, chạy thêm `--device cuda:0 --out "$out/urban-gpu"` với module experiment, sau đó chạy lại eval. Ba ca so sánh thiết bị sẽ được bỏ qua nếu không có lượt CUDA. Test giao diện `node tools/urban_lab/check_review.cjs "$out/review.html" "$out/urban/report.json"` dùng clip kiểm thử 32 frame. Để huấn luyện lại mạng Temporal đầy đủ, xem [quy trình train](TEMPORAL_4D_FLOW.md) và launcher `tools/run_phase1_temporal_4d.sh`. Lượt này giữ nguyên checkpoint để đo riêng tác động của tầng kết hợp.

## Các nhánh phối hợp

~~~mermaid
flowchart TD
    R[Camera, LiDAR, radar và ego pose] --> T[Kiểm tra token, mốc thời gian, hệ tọa độ]
    T --> P[LiDAR BEV nhanh và vùng chưa quan sát]
    T --> O[OCCFusion và CenterPoint]
    O --> C[Cache xác minh SHA-256 và căn chỉnh SE3]
    C --> K[Prior từ box, Doppler và cụm lịch sử]
    C --> M[Temporal 4D và residual]
    K --> M
    K --> G[Trọng số vận tốc theo dải tốc độ]
    M --> G
    M --> F[Occupancy ba mốc tương lai]
    G --> F
    C --> U[Temperature và tập conformal tại anchor]
    F --> H[Kiểm chứng hình học và động học]
    P --> V[Trang xem cục bộ]
    U --> V
    H --> V
    H --> D[Xếp hạng ca khó và thẻ hồi quy]
    D --> A[VLM tùy chọn và kỹ sư xem xét]
    V --> A
    X[Clip độc lập] --> Y[LK, RANSAC và sai khác ảnh]
    Y --> Z[Tái dựng offline với RTS]
    Z --> V
    F --> E[Đánh giá riêng sau khi đóng băng dự đoán]
    GT[GT và pose tương lai] --> E
~~~

| Khâu | Mã nguồn và hợp đồng |
| --- | --- |
| Dữ liệu | `VerifiedAssetLoader` đối chiếu cache. `load_causal_window_inputs` chỉ nhận lịch sử đến cutoff. Quy ước 200 × 200 × 16, 0,5 m/ô, gốc ở LiDAR. Khi thiếu sweep đúng thời điểm, benchmark CLR ghi thiếu đầu vào. |
| So sánh cảm biến | Ba checkpoint riêng CR, CL, CLR. Giữ cùng frame, seed và điều kiện. Ensemble dùng trọng số theo tên kịch bản đã biết trong mô phỏng. Không giả định biết thời tiết thật lúc chạy. |
| Dự báo | `tools/urban_lab/model.py` chạy checkpoint ConvGRU đã có và prior. Cùng dự báo occupancy với Temporal, chỉ phối hợp vận tốc. Đánh giá ba biến thể trên cùng 26 cửa sổ, cùng horizon và mask GT. |
| Học kết hợp | `FlowGate` chọn hệ số α trong {0, 0,25, 0,5, 0,75, 1} theo tốc độ prior. Công thức là v = v_prior + α(v_temporal − v_prior). Tối thiểu hóa tổng EPE trên voxel động có nhãn trong tập fit. Không có mẫu hoặc đồng điểm thì ưu tiên prior. Vùng trống và lớp tĩnh có vận tốc bằng 0. |
| Hiệu chuẩn | Học nhiệt độ sau dự đoán, sau đó fit ngưỡng free, dynamic, static và occupied trên nhóm scene khác. Cache chỉ có top-1, nên 16 lớp còn lại chia đều xác suất dư. `exact_set_size` đếm đúng số lớp dưới giả định này, kể cả tập rỗng. Đây là xấp xỉ phân phối gốc. |
| Kiểm chứng độc lập | `physics_guard.py` kiểm tra tia, vật thể nổi, khớp box, vận tốc và chiếu camera. Tầng này không ghi lại nhãn của mô hình. `audit.py` kiểm tra hash, tốc độ tương lai và so sánh GT sau khi cố định dự đoán. Các phép kiểm tra camera là chẩn đoán trên bản ghi đồng bộ theo sample, không phải tín hiệu điều khiển trực tuyến. |
| Rủi ro | So sánh các hành lang giả định của `risk_field.py` với giao hình chữ nhật xoay 4,7 × 2,1 m theo hướng vận tốc, tâm ô 0,5 m, tại 0,5 / 1 / 1,5 s. Vận tốc dưới 0,3 m/s dùng hướng +Y. Bản đồ bóng khuất và bất định thuộc thời điểm gốc. Giao đầu tiên là mốc rời rạc, không phải nhãn tai nạn hay TTC liên tục. |
| Khai thác | `hard_case_miner.py` dùng vi phạm vật lý, bất định, bất đồng theo thời gian, khác biệt cảm biến và hành lang rủi ro. Chọn top 5, dựng ảnh ghép và thẻ. Mặc định `--no-vlm`. Mô-đun VLM có sẵn chỉ bổ sung giả thuyết vào ca đã chọn, không sửa mask, hiệu chuẩn, thứ hạng hoặc duyệt. Mọi thử nghiệm ở đây đều chạy cục bộ. |
| Xem nhanh | `RayPreview.update` xử lý một lần quét, phân 720 góc, giữ điểm chạm, vùng tia đi qua, vùng khuất và vùng chưa biết riêng. Không kéo dài nhãn frame trước. Tầng này dùng ngưỡng cao tương đối với cảm biến và không dự đoán ngữ nghĩa. |
| Video | `VideoStream.update` nhận frame và thời gian tăng nghiêm ngặt. Dùng điểm góc, Lucas–Kanade hai chiều, kiểm tra sai số quay lại, RANSAC ước lượng chuyển động nền và bù độ sáng. Không đủ bằng chứng thì trả NaN. Chỉ offline được nhìn frame sau, dùng residual hai chiều, inverse perspective và RTS. Độ sâu và loại vật thể chỉ là proxy. Dữ liệu video thiếu hiệu chuẩn không được đưa vào phép đo mét, m/s hoặc TTC. |

### Đọc trạng thái và giới hạn

- `report.json` ghi thông số gate, phân chia dữ liệu, kết quả theo horizon, độ trễ, hash và bằng chứng theo frame. Mỗi NPZ có anchor, dự đoán 3 mốc, vector XYZ, vùng bất định, xung đột tia, bóng khuất và footprint. Lưu flow FP16 để tiết kiệm dung lượng sau khi tính dự báo. EPE, ADE, FDE tính với float32.
- Phân chia cho tầng bổ sung gồm 12 cửa sổ học gate tại 0061, 0553, 0655, 0757, 6 cửa sổ fit nhiệt độ tại 0796, 1077, 6 cửa sổ fit quantile tại 1094, 1100. Validation gồm 0103, 0916. Tất cả scene dành cho gate và hiệu chuẩn đều thuộc mini_train, có thể đã được dùng để học checkpoint nền. Cache box CenterPoint hiện chỉ có mini_val, nên nguồn prior ở bước fit và validation khác nhau. Cần bổ sung cache detection cho train trước khi kết luận về tổng quát hóa.
- Không dùng GT để cân trọng số cảm biến tại thời điểm dự đoán. Đường chấm điểm đọc annotation tương lai sau khi đã lưu bằng chứng. Phải giữ các kết quả không đạt mục tiêu coverage. Các voxel gần nhau và cửa sổ chồng lấn không độc lập.
- [Đánh giá replay trên Chromium](EVAL_REPLAY_2026-12-17.md) đo cả dựng ảnh, API cục bộ và giải mã trên trình duyệt sau khi nạp dữ liệu. Full Fusion chưa đạt 10 Hz. Clip thử nghiệm 2 Hz không chứng minh khả năng xử lý camera thật ở 30 Hz.
- Nút chọn thời gian thay đổi mốc dự báo. Hai bảng bên hiển thị bằng chứng tại anchor, không dùng ảnh cảm biến tương lai. Video có trục thời gian riêng. HTML hoạt động ngoại tuyến. Next.js đọc báo cáo và ghi lịch sử qua API cùng nguồn.
- Với cảnh báo ưu tiên, giữ các ô có bằng chứng LiDAR, hai tầng vật cản liên tiếp theo chiều cao, người đi bộ, xe hai bánh hoặc cọc tiêu. Các ô còn lại dùng số ô có vật cản trong vùng 3 × 3. Chọn ngưỡng trên 12 cửa sổ mini_train, 3 mốc và 5 độ lệch ngang, giảm FP với giới hạn mất tối đa 2% TP đã phát hiện trên tập fit. Luôn xem cả số giao gốc, nhất là khi đánh giá mất recall. Các mốc dịch ngang ±3,5 và ±7 m là kiểm tra giả định trên bản đồ có nhãn, không phải dữ liệu tai nạn.
- Đã đổi mức hiệu chuẩn danh nghĩa của Urban Lab từ 90% lên 95% trên cùng 6 cửa sổ, tách khỏi 6 cửa sổ học nhiệt độ. Đánh giá lại cả kích thước tập nhãn và coverage trên 26 cửa sổ chưa dùng cho bước fit. Mục tiêu theo dõi trên dashboard là 90%. Phase 2 cũ vẫn giữ cấu hình ban đầu để đối chiếu.

## Nguồn nghiên cứu và mức áp dụng

| Nguồn | Quyết định cho lab |
| --- | --- |
| [OccFusion](https://arxiv.org/abs/2403.01644) và [Occupancy Flow Fields](https://arxiv.org/abs/2203.03875) | Giữ mô hình đa cảm biến, tách không gian bị chiếm và chuyển động. Flow ở đây là vận tốc XYZ trong hệ anchor, không dùng trực tiếp metric của bộ Waymo. |
| [StreamingFlow, CVPR 2024](https://openaccess.thecvf.com/content/CVPR2024/papers/Shi_StreamingFlow_Streaming_Occupancy_Forecasting_with_Asynchronous_Multi-modal_Data_Streams_via_CVPR_2024_paper.pdf) và [GaussianWorld, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Zuo_GaussianWorld_Gaussian_World_Model_for_Streaming_3D_Occupancy_Prediction_CVPR_2025_paper.pdf) | Tham khảo cách xử lý thời gian và tái sử dụng trạng thái. Phiên bản này dùng cache, prior và Gaussian sẵn có, chưa huấn luyện lại Neural ODE hay GaussianWorld. |
| [UFMF, bản thảo 2026](https://arxiv.org/abs/2610.40947) | Dùng ý tưởng prior động học hỗ trợ bởi radar và residual học được. Gate ba dải tốc độ là thử nghiệm riêng của repo, không dùng kết quả tốc độ của bài báo. |
| [Guo và cộng sự, ICML 2017](https://proceedings.mlr.press/v70/guo17a.html) và [OCCUQ, 2025](https://arxiv.org/abs/2503.10605) | Đo ECE, Brier, NLL và theo dõi dịch chuyển phân phối. Đánh giá bất định theo nhóm và theo vùng thay vì chỉ đọc confidence trung bình. |
| [WeatherOcc3D, bản thảo 2026](https://arxiv.org/abs/2605.16127) | Cân nhắc độ tin cậy từng cảm biến khi thời tiết xấu. Lab ưu tiên stress test có seed và VLM ngoại tuyến có giám sát. Chưa ghép adapter CLIP vào checkpoint hiện tại. |
| [Video Depth Anything, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Chen_Video_Depth_Anything_Consistent_Depth_Estimation_for_Super-Long_Videos_CVPR_2025_paper.pdf) | Hướng thử nghiệm chiều sâu nhất quán qua thời gian. Chưa tải trọng số hoặc quy đổi độ sâu tương đối thành mét. |

### Đối chiếu nguồn Tesla

Trang [TESLA-Self-Driving-Car](https://github.com/TESLA-Self-Driving-Car) có các fork Apollo, CARLA và openpilot. [Danh sách repository](https://github.com/orgs/TESLA-Self-Driving-Car/repositories) được kiểm tra hiển thị những mục đầu cập nhật năm 2022. Chưa tìm thấy căn cứ xác nhận tổ chức này thuộc Tesla, Inc. Không dùng fork làm bằng chứng kiến trúc FSD.

- [Tesla Q3/2025, trang 8](https://assets-ir.tesla.com/tesla-contents/IR/TSLA-Q3-2025-Update.pdf#page=8) mô tả việc đưa một phần mô hình Robotaxi sang FSD v14. [Tesla Q1/2026, trang 8](https://assets-ir.tesla.com/tesla-contents/IR/TSLA-Q1-2026-Update.pdf#page=8) đề cập tới ca hiếm, encoder khi tầm nhìn thấp và tối ưu runtime của v14.3. Lab tham khảo cách đặt bài toán đo ca khó và độ trễ trên phần cứng đích.
- Tổ chức [teslamotors](https://github.com/teslamotors) công bố [Fleet Telemetry](https://github.com/teslamotors/fleet-telemetry). [Thông báo 2025 và 2026](https://developer.tesla.com/docs/fleet-api/announcements) ghi nhận các trường thống kê hành trình và tùy chọn chọn trường dữ liệu. Đây là nguồn tham khảo cho logging và giảm dữ liệu thu thập. Lab không kết nối xe, không dùng telemetry Tesla và không có mã nguồn hay trọng số FSD.

Xem [so sánh trước và sau tối ưu](EVAL_URBAN_2026-12-16.md) và [báo cáo ban đầu](EVAL_2026-12-16.md) để đối chiếu kết quả có thể đo lại.
