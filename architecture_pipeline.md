# Pipeline Hợp Nhất v3 (Urban ADAS & Drone Real-Time 4D Occupancy Lab)

[Kiểm chứng v3.5 có tải và mất gói](docs/EVAL_DRONE_NETWORK_V35.md) đạt 10 Hz trong 30 phút mỗi giao thức với cấu hình D. Mô phỏng trễ 4–12 ms, mất 1% bản ghi, tác vụ nền nice +10 dùng 50% một lõi. Đỉnh UDP 77,61 ms và WebSocket 74,34 ms. Khi tải cùng ưu tiên, UDP vẫn có 2 khung trễ ở cấu hình C.

[Đánh giá E2E v3.5 B](docs/EVAL_DRONE_V35.md) đạt 10 Hz trong 30 phút mỗi chế độ mô phỏng. Replay tối đa 67,69 ms, WebSocket loopback tối đa 87,32 ms. Cả 36.002 khung đều đúng hạn, đủ và không trùng.

[Đánh giá E2E v3.4 trong 30 phút mỗi chế độ](docs/EVAL_DRONE_V34.md) ghi nhận đủ khung ở 10 Hz. Bản canvas còn 3 khung Replay và 1 khung WebSocket vượt hạn 100 ms.

[Đánh giá v3.2](docs/EVAL_DRONE_V32.md) đo từ lịch phát cảm biến đến bản đồ trong Chromium, kiểm tra cả WebSocket và đối chiếu Sensor Health trên nuScenes validation ngoài mini.

## Hai quyết định đã chốt

1. Hỗ trợ đồng thời hai **lựa chọn vận chuyển UDP và WebSocket NDJSON**. Mỗi tiến trình nhận dùng một giao thức. Có bộ phát đường bay 6-DoF trên dữ liệu nuScenes, điều chỉnh góc, độ cao 10–40 m, tần số và xác suất mất gói.
2. Triển khai A → E trong repo. Giữ nhánh Urban ADAS và phiên bản offline cũ để đối chiếu. Mọi kết quả phục vụ nghiên cứu và cần người duyệt. Không có giao diện phát lệnh điều khiển phương tiện.

## Phạm vi có thể chạy

| Gói | Đường dẫn | Cách diễn giải |
|---|---|---|
| A | [Drone stream](tools/drone_stream/) | Bộ đệm 150 ms, nội suy SLERP, bù gyro, RANSAC/Kalman mặt đất, tia 3D và log-odds trong lưới cố định 200 × 200 × 16. Demo dùng một cảnh tĩnh, màu ảnh thật chiếu lên điểm LiDAR và radar raster hóa. Xe mô phỏng quan sát tập con của cùng đám mây. |
| B | [Fusion](tools/drone_stream/fusion.py) và [benchmark](tools/benchmark_fusion_robustness.py) | Lấy mẫu RGB ở 16 cao độ rồi gộp thành độ sáng và độ phủ theo giao diện 24 kênh của Student v12d. Chưa huấn luyện trọng số UAV riêng. Ba cấu hình xe được trộn bằng tín hiệu ảnh, mật độ LiDAR và tính nhất quán Doppler. Bảng trọng số cũ chỉ dùng đối chứng. |
| C | [Offline](tools/video_offline/metric_v3.py) | PnP RANSAC neo theo chiều cao máy ảnh, LK hai chiều và phần dư ở hai phía thời gian, gán Hungarian và RTS vị trí/vận tốc. Giữ pose cũ khi PnP thất bại. Mặt phẳng và màu/hình dạng chỉ là nhãn giả. Có thể cấp bản đồ lớp và chiều sâu ngoài. |
| D | [Safety](tools/drone_stream/safety.py) | Kiểm tra CPU chạy nền mỗi 10 khung khi rảnh, ghi thời điểm nguồn. Kiểm tra tia, độ cao, box và radar lân cận, vận tốc, lệch góc gá so với mốc đầu, bằng chứng bảo thủ. Cờ thiếu dữ liệu trả null. Tracker nhận boxes tùy chọn. FlowGate giữ vận tốc gốc khi chưa có nhánh flow độc lập. |
| E | [Drone live](web/frontend/components/DroneLab.tsx) và [API](web/backend/app/drone.py) | Từ /pipeline-v2 mở /drone-live. Engineer lưu khung mới nhất, kiểm tra số khung và SHA-256, tạo hồ sơ, gửi duyệt và chuyển liên kết cho Reviewer. Reviewer chỉ xem hồ sơ được phép. Phê duyệt vẫn giữ downstream_allowed=false. |

Tier 0 ghi seed.json. Tier 1 chạy Student và dự báo 0,5 / 1 / 1,5 s. Tier 2 của demo đọc kết quả OCCFusion đã tính cho đúng sample token trên luồng nền. Chỉ bản đồ hợp nhất nhận prior này. Listener chưa tự chạy Teacher cho dữ liệu phần cứng. Cần provider trả log-odds đã đăng ký cùng hệ tọa độ và thời điểm. Dữ liệu từ camera trên xe được tái chiếu thành ảnh UAV thưa, không thay thế tập UAV thật.

Diện tích vùng khuất được quan sát thêm tính trên các cột chưa có tia xe trong dấu chân xe giả định chuyển động (0, 4) m/s. Tỷ lệ này không định lượng xác suất tránh va chạm. Bản đồ ngữ nghĩa hiển thị mã lớp lớn nhất theo cột. Vùng trống trên bản đồ hình học chỉ được xác nhận bằng tia. Kết quả UQ, kiểm chứng và rà soát được tách khỏi tensor gốc.

## Chạy trên WSL từ gốc repo

Dùng môi trường rav25 đã có PyTorch, nuScenes mini, work_dirs/infer_mini_cuda_v2 và checkpoint work/lab-next15/v12d/model.pt. Có thể dùng --device geometry để bỏ qua Student hoặc --checkpoint để đổi đường dẫn. Cài phụ thuộc WebSocket một lần.

```bash
cd "/mnt/d/New folder/OCCFusion"
PY="$HOME/.venvs/rav25/bin/python"
"$PY" -m pip install --target .cache/drone-python -r requirements/drone.txt
bash tools/run_drone_v3.sh demo --frames 301 --hz 10 --loss .05 --seed 12 --preload
```

--preload chuẩn bị trước tối đa 1.000 bộ gói mô phỏng. Bỏ tùy chọn này để tạo gói trong lúc phát. --single-pass tắt nhánh ảnh lật của CUDA để đo đối chứng. Giữ cấu hình mặc định cho demo. Trên máy thử, phản hồi p95 vẫn vượt 100 ms ở 10 Hz.

Chạy viewer trong cửa sổ khác. Dừng viewer cũ trước khi thay bản production đang phục vụ. Nếu đã có Node và node_modules theo docs/WEB_VIEWER.md, chạy từ gốc repo.

```bash
export PATH="$PWD/.cache/toolchains/node/bin:$PATH"
(cd web/frontend && npm run build)
bash tools/run_web_viewer.sh
```

Mở http://127.0.0.1:3000/drone-live bằng Engineer. Thư mục trao đổi mặc định là work/drone-v3. Nếu thay đổi, dùng cùng đường dẫn tuyệt đối cho DRONE_V3_ROOT của API và --root của tiến trình nhận. Chỉ một tiến trình ghi cho mỗi thư mục.

### Hai tiến trình riêng trên loopback

```bash
# Cửa sổ nhận. Dùng --frames 0 khi cần chờ liên tục.
bash tools/run_drone_v3.sh listen --protocol ws --port 9876 --frames 301
# Cửa sổ phát sau khi nhận Ready. Đổi ws thành udp ở cả hai lệnh để thử UDP.
bash tools/run_drone_v3.sh send --protocol ws --port 9876 --frames 301 --hz 10 --loss .05
```

Mặc định 127.0.0.1, một nguồn cho mỗi cổng. Có thể đặt --bind theo địa chỉ trạm trên mạng lab cô lập. Giao thức cảm biến chưa có xác thực và mã hóa. UDP mỗi datagram chứa một record tối đa 65.507 byte. WebSocket nhận nhiều dòng NDJSON trong một message tối đa 4.000.000 byte. Không mở dịch vụ này trực tiếp ra Internet. Tất cả cảm biến dùng chung đồng hồ us nguyên, seq duy nhất theo từng loại. Kết thúc mỗi lần lấy mẫu bằng tick. Ví dụ tối thiểu hợp lệ

```jsonl
{"v":3,"kind":"pose","us":1000000,"seq":1,"xyz":[0,0,20],"xyzw":[0,0,0,1],"gyro":[0,0,0]}
{"v":3,"kind":"lidar","us":1000000,"seq":1,"points":[[1,0,-20,0.7,0]]}
{"v":3,"kind":"tick","us":1000000,"simulated":true}
```

- pose dùng XYZ mét trong hệ cục bộ trục Z lên, quaternion thân sang hệ cục bộ và gyro rad/s. Gateway chuyển RTK và IMU sang pose này.
- lidar dùng [x,y,z,reflectance,dt_us], radar dùng [x,y,z,vx,vy,vz,dt_us] trong trục thân đã bù ngoại chuẩn và vận tốc bản thân. Offset từ −150000 đến 0. Cần pose phủ đầu lần quét.
- camera dùng jpeg base64 tối đa 1920 × 1080, K 3 × 3 và body_from_camera 4 × 4. car dùng points XYZ đã đăng ký hệ cục bộ với gốc cảm biến xe (0,0,1.5). boxes dùng mảng boxes gồm detection_name, detection_score, translation XYZ và velocity XY trong hệ cục bộ.
- --calibration nhận NPZ từ tập hiệu chuẩn tách biệt với logits [N,17], truth [N] nguyên 0–16 và regions [N] bằng I(range ≥ 20 m) + 2 I(AGL ≥ 25 m). Tính conformal theo nhóm lớp, alpha 0,1, nhiệt độ 1. Báo cáo lấy một độ cao đại diện mỗi cột. JSD cần nhiều mô hình. Chưa xác minh coverage trên UAV.

### Offline và kiểm thử

```bash
"$PY" -m tools.video_offline.metric_v3 --height 1.6 --fps 2 --intrinsics 252 252 160 90
"$PY" -m pytest -q tests/test_drone_v3.py tests/test_fusion_stress.py
.venv-web/bin/python -m pytest -q web/backend/tests/test_drone.py web/backend/tests/test_urban_lab.py
.venv-web/bin/python tools/run_next_e2e.py --groups drone
"$PY" -m tools.benchmark_fusion_robustness --frames 2 --out-dir work/drone-stress-v3
```

Lệnh đầu dùng scene-0103 với tham số minh họa. Thêm --video clip.mp4 hoặc --frames-dir, thay --fps, --height và --intrinsics fx fy cx cy theo ảnh sau resize 320 × 180. --pitch đo theo độ chúc xuống, 90° nhìn thẳng xuống. --labels và --depth là tệp NPY [T,180,320] với lớp uint8 hoặc độ sâu quang học tương đối dương. Cần tối thiểu 10 điểm đường để neo độ sâu mỗi khung. work/video-v3 chứa occupancy.npz cuối chuỗi, flow_4d.npz dạng thưa [frame,track,class,x,y,vx,vy], gaussians_3d.json và summary.json. Không dùng làm GT.

## Kiểm chứng

Xem [nhật ký v3](docs/EVAL_DRONE_V3.md) để phân biệt số đo và mục tiêu.

---

## Phụ lục thiết kế gốc và định hướng nghiên cứu

Các phần 1–4 dưới đây giữ bối cảnh của đề xuất ban đầu. Các thông số tốc độ, thuật toán nâng cao và tài liệu tham khảo ở đây là mục tiêu nghiên cứu. Phạm vi đã chạy nằm trong bảng A–E và nhật ký kiểm chứng phía trên.

## 1. Chẩn đoán Sâu Mã Nguồn Hiện Tại trong Repo & Các Nút Thắt Cần Nâng Cấp

Qua đối chiếu trực tiếp mã nguồn và số liệu thực nghiệm đã đo trên **RTX 3050 Laptop 4GB**, repo hiện đang có **2 nhánh công nghệ rất mạnh nhưng chưa hợp nhất hoàn toàn**, đồng thời lộ rõ **5 nút thắt kỹ thuật cụ thể** khi mở rộng sang **Video có sẵn** và **Drone Real-Time**:

| Phân hệ / File trong Repo | Điểm mạnh đã đạt được | Nút thắt thực tế phát hiện trong code | Giải pháp nâng cấp không xung đột trong Pipeline v3 |
| :--- | :--- | :--- | :--- |
| **`tools/urban_lab/stream_features.py`** (dòng 17, 138–149) & **`stream_model.py`** (`StreamNet v2–v11`) | Tốc độ rất nhanh (**p95 ~67–80 ms @ 10 Hz** với CUDA Graph), có lọc Radar đa tỉ lệ `7×7 + 11×11` và tinh chỉnh VRU (`v10f/v11e`), đạt `~35.69% IoU`. | Camera chỉ giải mã **1 kênh xám `IMREAD_REDUCED_GRAYSCALE_8`** và chiếu cứng xuống **mặt phẳng phẳng `GROUND z = 0`** → mất toàn bộ ngữ nghĩa màu/chiều cao (`mIoU` kẹt ở `~10.65–11.50%` so với `23.07%` của Full Fusion) và **vỡ hoàn toàn khi Drone nghiêng `roll/pitch` hoặc bay cao `z = 10–50 m`**. | Thay phép chiếu phẳng `z=0` bằng **6-DoF Gravity-Aligned Multi-Height GPU `F.grid_sample` Feature Lifting** (`< 3 ms`), lấy mẫu đặc trưng RGB đa tầng cao dưới tư thế 6-DoF bất kỳ. |
| **`occfusion/multi_scale_inverse_matrixVT.py`** & **`fast_occfusion_runtime.py`** | Bản Full Fusion đạt `45.69% IoU / 22.79% mIoU`; `Cached-CSR + FP16` đã giảm forward từ `~31s` xuống `2.25s` và giảm 58.7% VRAM. | `Cached-CSR` khóa theo rig cố định trên mặt đất; khi lắp trên **Drone**, góc `roll/pitch` và độ cao mặt đất đổi liên tục mỗi gói tin làm mất hiệu lực cache CSR tĩnh. Ngoài ra `data_preprocessor.py` (dòng 56–94) vẫn dùng vòng lặp `for` thuần Python qua từng voxel (`~1.6–2.4s` prep). | Dùng **Vectorized GPU Scatter-Reduce VFE** + chạy `OccFusion` ở chế độ **Tier-2 Asynchronous Keyframe Teacher** (không chặn luồng 10–15 Hz), rót *Semantic Log-Odds Prior* xuống bản đồ trực tuyến. |
| **`tools/corruption/adverse_weather.py`** & **`benchmark_fusion_robustness.py`** | Đã chạy đủ 3 checkpoint `C+R`, `C+L`, `C+L+R` trên 6 kịch bản; `ADAPTIVE_ENSEMBLE` vượt `C+L+R` tới **+2.36% IoU** trong sương mù (`fog_s2`). | Trọng số `SCENARIO_HEALTH_WEIGHTS` đang đặt cố định theo tên kịch bản, khiến ở **`rain_s3`** nhánh `C+R` bị sọc mưa làm tụt `mIoU` còn `5.61%` kéo Ensemble (`30.45%`) thấp hơn `C+L+R` (`32.82%`). | Nâng lên **Self-Diagnosing Spatial Sensor-Health Gate**: tính trọng số $w_m(x,y)$ trực tiếp từ **Entropy/Gradient Camera + Tán xạ gần LiDAR + Độ mạch lạc Doppler Radar** (không cần biết trước tên thời tiết, thắng trọn 6/6 kịch bản). |
| **`tools/video_offline/reconstruct_video_4d.py`** & **`urban_lab/video.py`** | Đã có luồng tách nền/động hai chiều (forward + backward LK optical flow + 2-pass RTS-Kalman, `0.504s / 16 frames`). | Đang dùng `inverse_perspective_edge_proxy` (`metric_depth=False`), chưa khôi phục quỹ đạo camera 3D (VO/PnP) và mới gán 3 nhãn cơ bản (`road=11`, `manmade=15`, `car/ped`), chưa ra đủ 17 lớp ngữ nghĩa. | Nâng lên **Metric Depth Lifting (`Depth Anything V2` + Ground/Altitude Scale Anchor) + Lightweight Semantic Segmentation + Multi-View Pose VO** để sinh bản đồ 4D đủ lớp ngữ nghĩa cho cả video xe lẫn video Drone. |
| **Hai nhánh `Pipeline v2` và `Urban Lab`** | `Pipeline v2` mạnh về ConvGRU 4D (`20.40% mIoU`), 5-Check Physics, $\alpha$-OCC (`91.03%`) & GPT Vision; `Urban Lab` mạnh về `Tracker` Hungarian-Kalman, `FlowGate`, `conservative_alerts` & Live Stream `/urban-lab`. | Hai nhánh đang lưu báo cáo và chạy rời nhau, chưa tận dụng thế mạnh chéo (ví dụ `FlowGate` và `conservative_alerts` của `Urban Lab` chưa nối với `ConvGRU` và `Physics Guard` của `Pipeline v2`). | Hợp nhất thành **1 Pipeline Xuyên Suốt 7 Tầng** với định dạng gói dữ liệu cảm biến & bản đồ `Log-Odds + 3D Gaussians` dùng chung. |

---

## 2. Cơ Sở Học Thuật & Các Bài Báo SOTA (2024–2026) Áp Dụng Trực Tiếp

Mỗi thành phần trong pipeline đều dựa trên các công trình nghiên cứu đã kiểm chứng, được chọn lọc để **chạy thực tế trên GPU 4GB VRAM** và **không xung đột toán học**:

1. **Multi-Modal 3D/4D Occupancy Fusion (Camera – LiDAR – Radar):**
   - **OccFusion** (*Ming et al., IEEE T-IV / arXiv 2024*) — nền tảng 3 cấu hình `C+R`, `C+L`, `C+L+R` có sẵn trong repo.
   - **MetaOcc / TE-Occ / Doppler-Guided Radar-Camera-LiDAR Fusion** (*2024–2025*) & **FlashOCC** (*Yu et al., 2024*) — biểu diễn BEV Height-Channel 2D siêu tốc cho nhánh streaming kết hợp cổng tin cậy cảm biến theo thời tiết.
   - **CenterPoint** (*Yin et al., CVPR 2021*) + **Hungarian-Kalman Multi-Object Tracking** — cung cấp `mAP / NDS`, hộp 3D định hướng và vận tốc đối tượng neo cho trường flow.
2. **4D Occupancy Forecasting, Continuous Gaussians & Scene Flow:**
   - **GaussianWorld** (*Zuo et al., CVPR 2025*) & **GaussianFormer-2** (*Huang et al., CVPR 2025*) — biểu diễn vật thể động bằng **3D Probabilistic Gaussians liên tục** $(\boldsymbol{\mu}, \boldsymbol{\Sigma}, \mathbf{v}, \omega, c)$ kết hợp lưới voxel rời rạc để triệt tiêu nhiễu lượng tử hóa `0.5 m`.
   - **Cam4DOcc / OccProphet** (*CVPR / ICLR 2024–2025*) — kiến trúc *Observer–Forecaster* tách nhẹ phần dự báo không-thời gian 4D và trường vận tốc `Occupancy Flow`.
3. **Drone (UAV) Multi-Sensor Real-Time Mapping & Air-to-Ground Collaborative Perception:**
   - **UAV3D** (*2024–2025 Benchmark for 3D Perception of UAVs*) & **CoHFF / Air-to-Ground Collaborative Semantic Occupancy** (*2024–2025*) — chuẩn hóa biến đổi 6-DoF từ hệ thân Drone (*Body Frame*) về hệ mặt đất phẳng theo trọng trường (*Gravity-Aligned Ground Frame*) và hợp nhất Log-Odds xóa điểm mù che khuất cho xe mặt đất.
   - **OctoMap / Voxblox GPU Log-Odds Ray-Carving** (*Hornung et al. / Oleynikova et al.*) — khởi tạo bản đồ chiếm dụng + vùng trống tức thì (`< 10 ms`) ngay từ gói LiDAR/Radar đầu tiên truyền về từ Drone, chống trễ mạng và mất gói.
4. **Offline Video 4D Auto-Labeling:**
   - **OccAny** (*Valeo AI, 2025*), **DriveStudio / OmniRe** (*ICLR 2025 Spotlight*), **Depth Anything V2** (*NeurIPS 2024*) — tái tạo không-thời gian phi nhân quả (nhìn cả quá khứ & tương lai) tách 3 thành phần: *Nền tĩnh Log-Odds + Xe cứng RTS-Kalman + VRU biến dạng*.
5. **Kiểm chứng Vật lý, Hiệu chuẩn Bất định & Khai thác Ca khó với VLM:**
   - **$\alpha$-OCC** (*Hierarchical Conformal Prediction for 3D Occupancy, 2025*) + **Temperature Scaling** (*Guo et al.*) — hiệu chuẩn xác suất và bảo chứng độ phủ mẫu hữu hạn $P(Y \in \mathcal{C}_{1-\alpha}) \ge 1 - \alpha$ phân tầng theo nhóm lớp hiếm (VRU) và khoảng cách.
   - **Mobileye RSS** (*Shalev-Shwartz et al.*) + **SOTIF (ISO 21448)** + **VLM Corner-Case Diagnosis** — tách biệt kiểm chứng hình học/động học xác định với chẩn đoán ngữ cảnh đa phương thức bằng VLM.

---

## 3. Sơ Đồ Kiến Trúc Tổng Thể Pipeline v3 (7 Tầng Bổ Trợ Không Xung Đột)

```mermaid
flowchart TD
    subgraph L0["Tầng 0: Đa Nguồn Dữ Liệu & Drone Telemetry Ingestion"]
        D_CAR["nuScenes Ground Rig<br/>6 Cam + LiDAR + 5 Radar"]
        D_STRESS["Adverse Weather & Drift Simulator<br/>Mưa Beer-Lambert | Sương Koschmieder<br/>Đêm | Mất Cam/LiDAR | Lệch 6-DoF SE3"]
        D_DRONE["Online Drone C+L+R+IMU Stream<br/>Gói bất đồng bộ Wi-Fi/5G/UDP-NDJSON<br/>6-DoF Roll/Pitch Deskew + Gravity Alignment"]
        D_VID["Offline Video Có Sẵn (.mp4 / Clip)<br/>Dashcam Ô tô hoặc Video Drone Khảo Sát"]
    end

    subgraph L1["Tầng 1: Khởi Tạo Bản Đồ 3 Nhịp (Progressive Coarse-to-Fine) & Adaptive Fusion"]
        T0_SEED["Tier-0 Instant Geometric-Doppler Seed (~5-10 ms)<br/>3D Log-Odds Ray-Carving + RANSAC Ground + Radar Vr<br/>(Có bản đồ ngay Packet #1, chịu mất gói)"]
        T1_FAST["Tier-1 Fast 6-DoF StreamNet-3D (~25-65 ms, >=12 Hz)<br/>Multi-Height RGB F.grid_sample + 24-ch LiDAR/Radar BEV<br/>+ VRU Spatial Refiner (v11) + CUDA Graph FP16"]
        T2_HEAVY["Tier-2 Async Heavy Teacher & OEM Benchmark<br/>3 Cấu hình OccFusion: C+R | C+L | C+L+R (Vectorized VFE)<br/>+ CenterPoint 3D Detection (mAP, NDS, Box Velocity)"]
        ENS["Alg 1D: Self-Diagnosing Spatial Sensor-Health Log-Odds Fusion<br/>Trọng số động theo Entropy ảnh + Mật độ/Backscatter LiDAR + Coherence Radar<br/>+ Hợp nhất Air-to-Ground (Drone xóa điểm mù cho Xe)"]
    end

    subgraph L1_OFF["Nhánh Offline Video 4D Auto-Labeling (Phi Nhân Quả)"]
        OFF_1["Depth Anything V2 Metric + Ground/Altitude Scale Anchor"]
        OFF_2["2D Semantic/Instance Seg + Visual Odometry (PnP/Essential RANSAC)"]
        OFF_3["3-Way 4D Decomposition: Static Log-Odds + Rigid 2-Pass RTS-Kalman + VRU Gaussians"]
    end

    subgraph L2["Tầng 2: Hybrid Continuous-Discrete 4D Occupancy & Multi-Source Flow"]
        F_WARP["Alg 2A: 6-DoF SE3 Motion Warp & Bayesian Temporal Log-Odds Memory"]
        F_RAD["Alg 2B: Multi-Scale Coherent Radar (7x7+11x11) + 2-of-3 Motion Consensus Gate"]
        F_TRK["Alg 2C: Hungarian-Kalman 3D Object Tracker (ID liên tục & Covariance)"]
        F_GS["Alg 2D: Continuous CTRV 3D Dynamic Gaussians (trượt mượt không bậc thang)"]
        F_GRU["Alg 2E: Learned BEV-2D Residual ConvGRU + Speed-Binned FlowGate"]
    end

    subgraph L3["Tầng 3: 6 Chốt Kiểm Chứng Hình Học - Động Học Xác Định (100% CPU, Tách Biệt AI)"]
        P_3A["Check 3A: 3D Slant/Horizontal Ray-Casting Free-Space Check"]
        P_3B["Check 3B: Gravity-Aligned Ground & Floating-Artifact Check"]
        P_3C["Check 3C: Cross-Modal Box <-> Occupancy <-> Radar Consistency"]
        P_3D["Check 3D: Class Kinematic Speed/Turn Bounds & Static-Zero-Flow"]
        P_3E["Check 3E: Online Extrinsic & Drone Gimbal/IMU Drift Detector"]
        P_3F["Check 3F: Multi-Witness Evidence Support & Conservative Alert Filter"]
    end

    subgraph L4["Tầng 4: Độ Bất Định Hiệu Chuẩn & Bảo Chứng Thống Kê"]
        U_TEMP["Alg 4A: Temperature / Class-Vector Scaling (Tối ưu ECE, Brier, NLL)"]
        U_CONF["Alg 4B: Range & Altitude-Stratified Split Conformal (alpha-OCC + Exact Set Size)"]
        U_JSD["Alg 4C: Aleatoric Entropy + Epistemic Temporal & Cross-Modal JSD"]
    end

    subgraph L5["Tầng 5: Trường Rủi Ro 4D Đa Góc Nhìn (Chỉ Cảnh Báo Phân Tích)"]
        R_TTC["Alg 5A: Oriented Footprint 4D Corridor TTC & PET"]
        R_RSS["Alg 5B: Mobileye RSS Longitudinal/Lateral Safety Envelopes"]
        R_SHD["Alg 5C: Occlusion-Shadow Emergence Risk & Drone Overwatch Blind-Spot Gain"]
        R_WIF["Alg 5D: Counterfactual Multi-Trajectory What-If Probe"]
    end

    subgraph L6["Tầng 6: Khai Thác Ca Khó Tự Động, VLM & Web Lab Kiểm Duyệt"]
        M_SCR["Alg 6A: 5-Axis Deterministic Hard-Case Miner & SOTIF/ODD Tagger"]
        M_VLM["Alg 6B: VLM Root-Cause Assistant (OpenAI GPT Vision)<br/>6-Cam/Drone View + BEV + Cờ Vật Lý -> Báo cáo nháp"]
        M_REG["Alg 6C: Closed-Loop ODD Regression Scenario Card"]
        WEB["Alg 6D: Unified RAV25 Web Lab (/, /pipeline-v2, /urban-lab, /drone-live)<br/>Luồng duyệt Engineer -> Reviewer khóa SHA-256 (downstream_allowed=false)"]
    end

    D_CAR & D_STRESS --> T1_FAST & T2_HEAVY
    D_DRONE --> T0_SEED & T1_FAST
    D_DRONE -. "Keyframe async" .-> T2_HEAVY
    T0_SEED & T1_FAST & T2_HEAVY --> ENS

    D_VID --> OFF_1 --> OFF_2 --> OFF_3

    ENS & OFF_3 --> F_WARP & F_RAD & F_TRK
    F_WARP & F_RAD & F_TRK --> F_GS --> F_GRU

    F_GRU --> P_3A & P_3B & P_3C & P_3D & P_3E & P_3F
    F_GRU --> U_TEMP --> U_CONF & U_JSD

    P_3A & P_3B & P_3C & P_3D & P_3E & P_3F & U_CONF & U_JSD --> R_TTC & R_RSS & R_SHD & R_WIF
    R_TTC & R_RSS & R_SHD & R_WIF --> M_SCR --> M_VLM --> M_REG --> WEB
```

---

## 4. Thiết Kế Chi Tiết Từng Phân Hệ & Cơ Chế Phối Hợp Không Xung Đột

### 4.1. Phân hệ Mới Trọng Tâm: Online Real-Time Map Initialization từ Drone (Camera + LiDAR + Radar + IMU)

Khi một Drone mang cụm `Camera + LiDAR mỏng nhẹ + mmWave/4D Radar + IMU/RTK` bay trên đô thị và truyền dữ liệu về máy trạm mặt đất, có **4 thách thức vật lý khác hẳn ô tô** và được giải quyết bằng chuỗi **4 thuật toán nối tiếp không xung đột**:

1. **Chuẩn hóa Khung Tọa Độ Trọng Trường Mặt Đất (`6-DoF Gravity-Aligned Ground Frame` $\mathcal{F}_G$):**
   - Drone nghiêng `roll` ($\phi$) và `pitch` ($\theta$) liên tục khi giữ vị trí hoặc bay tới, đồng thời bay ở độ cao $h_{\text{AGL}} \in [5\text{m}, 50\text{m}]$.
   - **Thuật toán:** Dùng quaternion từ IMU tách ma trận quay khử nghiêng $\mathbf{R}_{\text{level}}(\phi, \theta)$ sao cho trục $+Z_G$ luôn song song vector trọng trường $-\mathbf{g}$. Tiếp theo, ước lượng cao độ mặt đường $z_{\text{ground}}$ dưới chân Drone bằng **RANSAC mặt phẳng từ phân vị thấp của điểm LiDAR/Radar kết hợp bộ lọc Kalman 1D theo cao độ**. Lưới occupancy `200×200×16` (`[-50, 50]m × [-50, 50]m × [-1.5, +6.5]m` tính từ $z_{\text{ground}}$) được neo cố định trên mặt đất đô thị → **tái sử dụng 100% toàn bộ các tầng dự báo 4D, kiểm chứng vật lý và tính rủi ro va chạm của ô tô ở hạ nguồn!**
2. **Bộ Đệm Vòng Đồng Bộ Nhân Quả & Bù Trễ Mạng (`Causal Telemetry Ring-Buffer & SE(3) Deskewing`):**
   - Dữ liệu truyền từ Drone qua Wi-Fi/5G/UDP đến trạm có độ trễ lệch nhau (`Camera H.264/JPEG` trễ hơn `Radar/IMU` 20–80 ms, có thể rớt gói).
   - **Thuật toán:** Trạm duy trì buffer nhân quả `150 ms` theo timestamp phần cứng của Drone; nội suy tư thế `SE(3)` bằng **SLERP + vận tốc góc IMU** để đưa mọi điểm LiDAR/Radar và khung ảnh Camera về đúng mốc neo $t_{\text{anchor}}$. Nếu mất gói Camera hoặc LiDAR trong một chu kỳ, pipeline tự động hạ bậc mềm (*graceful fallback*) sang các cảm biến còn lại mà không treo luồng.
3. **Khởi Tạo Bản Đồ Real-Time 3 Nhịp (*Zero-Cold-Start Progressive Mapping*):**
   - **Nhịp 0 (`Tier-0 Geometric-Doppler Seed`, `~5–10 ms`):** Ngay khi nhận gói LiDAR + Radar đầu tiên của vùng bay mới, thực hiện *3D Log-Odds Voxel Splatting + Free-Space Ray-Carving* để hiện ngay bản đồ vùng trống/vật cản và vector vận tốc Doppler trên màn hình kỹ sư trong **dưới 15 ms**.
   - **Nhịp 1 (`Tier-1 6-DoF StreamNet-3D`, `~25–65 ms`, `10–15 Hz`):** Đưa đặc trưng `24-ch LiDAR/Radar` cùng đặc trưng ảnh RGB lấy mẫu qua **GPU 6-DoF `F.grid_sample`** tại 16 mặt phẳng độ cao vào mạng nhẹ `StreamNet-3D` (FP16/CUDA Graph) → gán nhãn đầy đủ 17 lớp ngữ nghĩa và dự báo 4D flow `+0.5s, +1.0s, +1.5s` theo thời gian thực.
   - **Nhịp 2 (`Tier-2 Async Heavy OccFusion Teacher`, chạy nền không chặn):** Cứ mỗi keyframe (hoặc khi độ bất định epistemic tăng cao), worker nền chạy `OccFusion (C+L+R / C+L / C+R)` và cập nhật *Bayesian Log-Odds Prior* vào bản đồ chung thông qua hệ số suy giảm theo tuổi dữ liệu $\gamma^{\Delta t}$.
4. **Hợp Nhất Góc Nhìn Trên Cao & Mặt Đất (*Air-to-Ground Occlusion Eradication*):**
   - Khi có cả dữ liệu xe ADAS mặt đất và Drone bay trên cao (hoặc Drone bay mô phỏng góc nhìn nadir/oblique trên cảnh đô thị), hai bản đồ xác suất được gộp trong không gian **Log-Odds có hiệu chuẩn nhiệt độ $T_k$** và trọng số tầm nhìn $v_k(\mathbf{x}) \in \{0, 1\}$ (xác định bằng ray-casting):
     $$L_{\text{fused}}(\mathbf{x}) = L_0 + \sum_{k \in \{\text{car}, \text{drone}\}} v_k(\mathbf{x}) \cdot w_{\text{health}, k}(\mathbf{x}) \cdot \frac{\mathbf{z}_k(\mathbf{x})}{T_k}$$
   - Vùng bị xe buýt/xe tải che khuất đối với xe mặt đất ($v_{\text{car}}(\mathbf{x}) = 0$) nhưng nhìn thấy trực tiếp từ Drone ($v_{\text{drone}}(\mathbf{x}) = 1$) được điền đầy dựa trên bằng chứng cảm biến thật thay vì đoán mò, đồng thời đo được chính xác chỉ số **Blind-Spot Risk Reduction (%)**!

---

### 4.2. Phân hệ So Sánh Sensor Fusion Cho Doanh Nghiệp Ô Tô ADAS & Self-Diagnosing Ensemble

Để phục vụ kỹ sư OEM đánh giá chi phí – hiệu năng – độ bền thời tiết giữa các gói phần cứng cảm biến:
- **4 Cấu hình song hành:**
  1. `Camera + Radar (C+R)` — gói tiết kiệm chi phí (không cần LiDAR), mạnh về vận tốc Doppler xuyên sương mù.
  2. `Camera + LiDAR (C+L)` — mạnh về hình học chi tiết trong thời tiết quang đãng / ban đêm.
  3. `Camera + LiDAR + Radar (C+L+R)` — gói cao cấp đa dư thừa vật lý.
  4. **`Self-Diagnosing Spatial Sensor-Health Ensemble` (Nâng cấp mới khắc phục `rain_s3`):**
     - Không dùng trọng số gán tay theo kịch bản! Tại mỗi ô không gian BEV $(x, y)$, mô-đun tự tính 3 chỉ số sức khỏe cảm biến trực tiếp từ tín hiệu thô (`~2 ms` CPU):
       - $h_{\text{cam}}(\theta)$: Độ sắc nét gradient Sobel chuẩn hóa $\times (1 - \text{Normalized Entropy})$ theo từng góc phương vị camera $\theta$ (tự phát hiện camera bị mưa nhòe, lóa sáng, sương mù hoặc mất tín hiệu `cam_front_drop`).
       - $h_{\text{lidar}}(r, \theta)$: Tỷ lệ điểm phản hồi hợp lệ chia cho tỷ lệ nhiễu tán xạ gần (*near-field rain/fog backscatter ratio* trong bán kính `2–10 m`).
       - $h_{\text{radar}}(x, y)$: Năng lượng đồng thuận vận tốc Doppler đa lân cận (`7×7` vs `11×11` từ `stream_flow.py`).
     - Nhờ đó, trong mưa cực nặng (`rain_s3`), khi $h_{\text{cam}}$ sụt mạnh làm `C+R` mất khả năng phân lớp ngữ nghĩa, cổng tự động hạ trọng số `C+R` và giữ ưu thế hình học của `C+L+R`, khắc phục hoàn toàn điểm tụt ở thực nghiệm trước!

---

### 4.3. Phân hệ Offline Video 4D Auto-Labeling (Cho Video Có Sẵn từ Xe hoặc Drone)

Xử lý **phi nhân quả** (được phép nhìn toàn bộ chuỗi frame từ đầu đến cuối clip `.mp4` để đạt chất lượng bản đồ cao nhất, tách biệt 100% khỏi nhánh Online nhân quả):
1. **Metric Depth & Scale Anchoring:** Kết hợp mô hình ước lượng độ sâu đơn ảnh (`Depth Anything V2` khi có trọng số hoặc bộ ước lượng hình học đa tỉ lệ có hiệu chuẩn nội tham số) được **neo tỉ lệ mét tuyệt đối** bằng cao độ lắp camera (xe) hoặc độ cao bay $h_{\text{AGL}}$ (Drone).
2. **Multi-Frame Visual Odometry & Bidirectional Motion Segmentation:** Khôi phục chuỗi tư thế tương đối `SE(3)` giữa các frame bằng trích chọn đặc trưng + `Essential Matrix / PnP RANSAC`, kết hợp luồng quang học thuận – nghịch có kiểm tra nhất quán vòng lặp (*forward-backward consistency* từ `urban_lab/video.py`).
3. **Semantic-Instance Lifting & 3-Way 4D Decomposition:**
   - **Lớp 1 — Nền tĩnh (`Static World`):** Tích lũy **Multi-Frame Log-Odds Voxel Grid** kèm khử nhiễu tia xuyên thấu để tạo mặt đường, tòa nhà, cây cối, dải phân cách sắc nét.
   - **Lớp 2 — Phương tiện cứng (`Rigid Vehicles`):** Liên kết tracklet qua toàn bộ video và làm mượt quỹ đạo + vận tốc $(x, y, \psi, v, \omega)$ bằng **Bộ lọc làm mượt 2 chiều Rauch–Tung–Striebel (2-Pass RTS Kalman Smoother)**.
   - **Lớp 3 — Người đi bộ / Xe hai bánh (`Non-Rigid VRUs`):** Biểu diễn bằng **3D Semantic Gaussians** giữ biên độ an toàn mềm và xuất trực tiếp ra định dạng chuẩn của Lab (`occupancy.npz`, `gaussians_3d.json`, `flow_4d.npz`).

---

### 4.4. Hợp Nhất Dự Báo 4D, 6 Chốt Kiểm Chứng Vật Lý CPU, Conformal UQ & Khai Thác Ca Khó VLM

| Tầng | Tổ hợp thuật toán bổ trợ (hợp nhất `Pipeline v2` + `Urban Lab`) | Cơ chế không xung đột & Chỉ số đầu ra |
| :--- | :--- | :--- |
| **Dự báo 4D & Flow** | `6-DoF SE(3) Decay Prior` + `Multi-Scale Coherent Radar (7×7/11×11)` + `2-of-3 Consensus Gate` + `Hungarian-Kalman Tracker` + `CTRV 3D Dynamic Gaussians` + `BEV-2D Residual ConvGRU` + `Speed-Binned FlowGate` | Prior giải quyết chuyển động vật lý đã xác nhận; ConvGRU zero-init chỉ học phần dư hoàn thiện che khuất; `FlowGate` tối ưu trọng số theo dải vận tốc. Đo: **IoU, mIoU (+0.5s/+1.0s/+1.5s), mAP/NDS, Moving & Stationary EPE, ADE, FDE**. |
| **6 Chốt Vật lý CPU** | `3A` Slant/3D Ray-Casting + `3B` Gravity Ground/Floating + `3C` Box↔Occ↔Radar + `3D` Kinematic Bounds + `3E` Extrinsic/Gimbal Drift + **`3F` Multi-Witness Conservative Support (`evidence_score`)** | Chạy 100% code xác định trên CPU (`< 50 ms`), chỉ sinh cờ vi phạm và lớp cảnh báo đã xác thực (`confirmed_alerts ⊆ raw_occupancy`), tuyệt đối không ghi đè tensor dự đoán của AI. |
| **Độ bất định UQ** | `Temperature Scaling` ($T$) + **`Range/Altitude-Stratified Hierarchical Split Conformal` ($\alpha$-OCC)** + `Exact Conformal Set Size` (`1..17`) + `Aleatoric Entropy & Epistemic JSD` | Chia nhóm quantile riêng cho `{Free, Static, Dynamic VRU/Vehicle}` $\times$ `{Near <20m, Far ≥20m}` giúp bảo chứng $P(Y \in \mathcal{C}_{1-\alpha}) \ge 1-\alpha$ cho người đi bộ/xe máy ở xa mà không phình to tập dự đoán ở gần. |
| **Trường rủi ro 4D** | `Oriented Ego-Footprint Corridor TTC` (`oriented_exposure`) + `Mobileye RSS` + `Occlusion-Shadow Emergence & Drone Blind-Spot Gain` + `3 Counterfactual What-If Corridors` | Chỉ xuất bản đồ nhiệt rủi ro và thời gian giao cắt đầu tiên (`first_overlap_s`, `first_alert_s`) để kỹ sư phân tích; khóa cứng `downstream_allowed = false`. |
| **Hard-Case & VLM** | `5-Axis Hard-Case Scorer` + `SOTIF/ODD Rule Tagger` + `OpenAI GPT Vision Root-Cause Diagnosis` + `Auto ODD Regression Scenario Card` + `Web Lab Engineer → Reviewer` | Bộ chấm điểm CPU lọc Top-K ca khó trước (tiết kiệm >95% chi phí API); VLM chỉ sinh giả thuyết lỗi & checklist kiểm tra dưới trạng thái `pending_engineer_review`. |

---
