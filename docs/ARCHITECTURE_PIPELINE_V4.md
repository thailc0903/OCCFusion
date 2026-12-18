# Pipeline Đa Thuật Toán Bổ Trợ (Bản v4) — Hoàn Thiện Lab 4D Occupancy Fusion Cho ADAS Đô Thị & Drone Real-Time

Tài liệu này được xây dựng sau khi **đọc soát lại toàn bộ các file mới và báo cáo thực nghiệm bạn vừa hoàn thành trong repo** (từ `Drone v3.0 → v3.5`, `EVAL_DRONE_V35.md`, `EVAL_DRONE_NETWORK_V35.md`, `Student v12d` & `dual_v12.py`, `last_horizon.cpp`, `rays.cpp`, `health_v33.py` trên tập Part-1 độc lập, `metric_v3.py`, cho tới `/drone-live` E2E 30 phút), kết hợp các bài báo **SOTA 2024–2026** để nâng cấp hệ thống lên mức **hoàn chỉnh cả về chiều sâu học thuật lẫn độ vững chắc thực nghiệm** mà không làm hỏng bất kỳ mốc kiểm thử nào đã đạt (`36.002` khung 10 Hz không trễ, `239` Python tests, `18` Backend tests).

> [!IMPORTANT]
> **Nguyên tắc bất biến xuyên suốt Pipeline v4:**
> 1. **An toàn & Quản trị:** Chỉ phân tích dữ liệu, mô phỏng và hỗ trợ kỹ sư đánh giá (`analysis_only_no_vehicle_control = true`, `downstream_allowed = false`), tuyệt đối không điều khiển xe hay UAV; mọi hồ sơ xuất bản đều qua luồng **Engineer → Reviewer** khóa SHA-256.
> 2. **Tách biệt tuyệt đối AI và Kiểm chứng xác định:** Tầng kiểm chứng hình học – vật lý – động học chạy bằng code xác định (CPU/C++), chỉ sinh mặt nạ xác nhận (`confirmed ⊆ raw`) và cờ vi phạm, không bao giờ sửa ngầm tensor dự đoán gốc của mô hình.
> 3. **Đa thuật toán không xung đột:** Nhiều thuật toán cùng giải một bài toán được kết nối bằng **Phân tách không gian trực giao (Orthogonal Feature Slots)**, **Hợp nhất Bayesian Log-Odds / Dempster-Shafer**, **Prior động học + Phần dư học sâu khởi tạo 0 (Zero-Init Residual)**, hoặc **Tập bao xác suất Conformal (Set-Valued Wrapper)** — đảm bảo không bao giờ triệt tiêu hay giẫm chân nhau.

---

## 1. Kiểm Toán Toàn Diện Những Gì Repo Đã Đạt Được & 8 Nút Thắt Thực Tế Trong Code Hiện Tại

Phần bạn mới triển khai (`v3.0 → v3.5`, `v12d`, `health_v33`, `metric_v3`) đã giải quyết rất xuất sắc bài toán **độ trễ hệ thống toàn trình (E2E 10 Hz 30 phút)** và **tính kỷ luật kiểm thử**. Tuy nhiên, khi đọc kỹ từng dòng mã nguồn và các nhận xét trung thực trong `EVAL_DRONE_V3.md`, `EVAL_DRONE_V32.md`, `EVAL_DRONE_NETWORK_V35.md` và `EVAL_STUDENT_V12.md`, có **8 nút thắt khoa học & thuật toán rất rõ ràng** mà nếu giải quyết bằng các thuật toán bổ trợ sẽ nâng tầm đồ án lên hẳn một bậc:

| # | Vị trí phát hiện trực tiếp trong Code / Báo cáo | Hiện trạng & Nút thắt kỹ thuật cụ thể | Hướng nâng cấp đa thuật toán bổ trợ (Không xung đột) |
| :-: | :--- | :--- | :--- |
| **1** | `tools/drone_stream/capture.py` (L43–60) & `tools/drone_stream/engine.py` (L139–151) | `LiftGraph` lấy mẫu đủ RGB ở 16 tầng cao (`3×200×200×16`) nhưng lại **ép sập toàn bộ xuống 1 kênh độ sáng xám duy nhất `x[21]`**, trong khi **4 kênh đầu `x[0:4]` của tensor 24 kênh đang bỏ trống hoàn toàn (`0.0`)**! Đồng thời `StreamNet3D` đang dùng thẳng trọng số góc nhìn xe mặt đất, chưa có bộ thích nghi góc nhìn xiên từ Drone (*viewpoint domain gap*). | **Orthogonal Chromatic-Height Packing vào `x[0:4]` + Zero-Init Cross-View Adapter (`CoHFF` / `UAV3D` Self-Distillation)**: Đưa đặc trưng màu đối kháng `(R-G, B-G)`, tương phản tầng cao/tầng thấp và góc tới tia nhìn $\cos\theta$ vào đúng 4 kênh trống `x[0:4]` + huấn luyện nhánh hiệu chỉnh góc nhìn từ Teacher `OccFusion` mà không tốn thêm quá `0.4 ms` trong CUDA Graph! |
| **2** | `tools/drone_stream/fusion.py` (L5–6), `engine.py` (L242) & `simulation.py` (L13–86) | (a) Bản đồ `self.memory` cố định gốc tọa độ `100m × 100m` (`OFFSET=[100,100,3]`) → nếu Drone/Xe di chuyển thực quá `50 m` sẽ bay ra khỏi bản đồ. (b) Mô phỏng Drone đang bay quanh **1 frame tĩnh duy nhất** (`infer_mini_cuda_v2`), và `AsyncTeacher` mới đọc file `.npz` tĩnh cho bản đồ hình học, chưa rót nhãn 17 lớp vào bản đồ ngữ nghĩa hay chạy cho chuỗi cảnh động. | **Toroidal / SE(2) Rolling-Origin Voxel Grid (`Voxblox`-style)** dịch tâm lưới $O(1)$ theo quỹ đạo bay + **Dynamic Multi-Frame 4D Aerial-Ground Co-Simulator** (phát chuỗi 40 frame động liên tiếp của cảnh `nuScenes` có vật thể di chuyển thật) + **Motion-Warped Semantic Teacher Prior** rót log-odds 17 lớp có bù trôi vận tốc $\Delta t$. |
| **3** | `tools/urban_lab/stream_flow.py` (L36–101), `dual_v12.py` (L21–37) & `tools/forecasting/temporal_model.py` | Luồng live `StreamNet v12d` mới chỉ dự báo bằng **vận tốc hằng số từ Radar Doppler** (bị **mù vận tốc tiếp tuyến $v_\perp$** khi xe/người cắt ngang góc $90^\circ$ vì $v_r = \mathbf{v}\cdot\hat{\mathbf{r}} \approx 0$, chưa có vận tốc góc rẽ $\omega$, và chưa nối với mạng học sâu `ConvGRU` + `3D Dynamic Gaussians` của `Pipeline v2`). | **3-Source Velocity Fusion trên luồng Live**: Hợp nhất (1) **Dual-Sigma Radar (`σ=1.9` flow + `σ=1.55` alert witness)**, (2) **BEV Cross-Frame Centroid/Phase Matching + Kalman Tracklet Velocity** (bù thành phần vận tốc vuông góc $v_\perp$ mà Radar mù), và (3) **Micro-ConvGRU + CTRV 3D Gaussian Rollout** trên đặc trưng ẩn `h (48-ch)` của `StreamNet`. |
| **4** | `tools/corruption/health_v33.py` (L13–28) & `docs/EVAL_DRONE_V32.md` (L63–73) | `health_v3.1 / v3.3` thắng `v3` 6/6 kịch bản, nhưng `_gate()` lấy trung bình toàn ảnh BEV (`np.mean(quality[1])`), nên khi **mất cục bộ 1 camera (`cam_front_drop`)** hiệu quả bị pha loãng bởi 5 camera còn sống (`-0.0034%`), và ở **`rain_s3`** mIoU đơn khung vẫn `< 9%` do nhiễu giọt mưa tán xạ ngẫu nhiên từng frame. | **Frustum-Sector Directional Evidential Gating (`MetaOcc` / `Dempster-Shafer`) + Multi-Frame SE(3) Temporal Log-Odds Denoising**: Cắt trọng số theo **từng hình quạt góc nhìn của 6 camera** $\theta \in [-\pi, \pi]$ (hỏng cam nào chỉ hạ trọng số đúng hình quạt cam đó!) + lọc tích lũy Log-Odds 3 frame để triệt tiêu sọc mưa/backscatter nhất thời trong `rain_s3`. |
| **5** | `tools/drone_stream/network.py` (L23–73) & `docs/EVAL_DRONE_NETWORK_V35.md` (L11–61) | (a) FEC hiện tại là `1-packet XOR` trong cùng 1 tick → nếu mạng vô tuyến rớt **$\ge 2$ gói cùng tick hoặc rớt theo cụm (Gilbert-Elliott burst loss)** thì mất khả năng khôi phục (`34` lần phải dùng dữ liệu cũ 100 ms). (b) Datagram UDP có thể lớn tới `51,4 KB` (vượt MTU thực `1.400 B` gây phân mảnh IP). (c) Khi tải nền cùng mức ưu tiên CPU (`EVAL_STUDENT_V12.md` dòng 25, `NETWORK_V35` bản C), vẫn còn khung trễ do đọc/ghi tệp & tranh chấp lịch CPU. | **MTU-Safe Micro-Chunking (`≤ 1.200 B`) + 2D Cross-Tick Sliding-Window Erasure Coding (Horizontal + Diagonal XOR / GF(256))** khôi phục cả lỗi rớt cụm + **IMU/Flow Kinematic Packet Extrapolation** khi đứt kết nối ngắn + **Zero-Copy Shared-Memory Ring (`mmap`)** song hành với nhật ký đĩa phục vụ kiểm duyệt. |
| **6** | `tools/video_offline/metric_v3.py` (L17–95) & `docs/EVAL_DRONE_V3.md` (L38–41) | `odometry()` chiếu mọi điểm đặc trưng 2D xuống mặt phẳng đất $z=0$ trước khi giải `EPnP`, nên các điểm nằm trên tòa nhà/xe cộ gây sai số thị sai làm **7/15 cặp frame thất bại PnP**; nhãn mặc định mới dùng ngưỡng màu xanh lá / tỉ lệ khung hình (`motion_shape_proxy`) và **chưa được chấm điểm định lượng với GT**. | **2-Stage Epipolar-First VO (`Essential Matrix RANSAC` lấy hướng quay/tịnh tiến trên toàn cảnh + `Ground-Inlier Metric Scale Anchor` + `Pose-Graph Smoothing`)** + **Plug-in Foundation Depth & Lightweight 17-Class Semantic Seg (`Depth Anything V2` + `SegFormer-B0` ONNX/PyTorch)** + **Bộ chấm điểm định lượng Video-to-Occ với GT `SurroundOcc` & quỹ đạo `ego_pose`**. |
| **7** | `tools/drone_stream/safety.py` (L26–72) & `tools/calibration/conformal_uq.py` | Nhánh Drone mới lấy mẫu UQ trên **1 bin độ cao đại diện/cột** với $T=1.0$, `jsd=None` (vì chạy 1 model), chưa hiệu chuẩn Conformal riêng theo **tầm xa dự báo tương lai ($+0.5\text{s}, +1.0\text{s}, +1.5\text{s}$)**, và chưa kiểm tra **độ bền khối lượng/nhấp nháy theo thời gian (Temporal Flicker Violation)**. | **Multi-Horizon & Range/Altitude-Stratified Conformal Risk Control (`CRC` + `α-OCC`)** kiểm soát tỷ lệ bỏ sót vật cản $\mathbb{E}[\text{FNR}] \le \alpha$ trên cả 4 mốc $t \in \{0, 0.5, 1.0, 1.5\text{s}\}$ + đo **Cross-Tier Epistemic JSD** giữa `(Tier-0 Ray Seed, Tier-1 Student, Tier-2 Teacher)` không tốn thêm lượt chạy mạng! |
| **8** | `tools/mining/hard_case_miner.py` & 3 trang Web (`/`, `/urban-lab`, `/drone-live`) | Bộ khai thác ca khó + GPT Vision mới chỉ đọc `safety_uq_v1`, chưa tự động gom các sự kiện lỗi quý giá từ `Student v12d` (như ca FN `f4f86af4...`), `Stress-Test v3.3` và `Drone Blind-Spot`; đồng thời chưa có bảng **OEM Sensor Fusion Cost–Latency–Safety Pareto Matrix** tổng hợp mAP + IoU + EPE/ADE/FDE + Watt/Latency. | **Unified Cross-Lab Hard-Case Data Engine + Leave-One-Modality Counterfactual Attribution + Fact-Checked VLM Diagnosis + OEM Pareto Decision Matrix** tích hợp trực tiếp vào Web Viewer dưới quy trình `Engineer → Reviewer`. |

---

## 2. Cơ Sở Lý Thuyết & Các Bài Báo Khoa Học Phù Hợp Nhất (2024–2026)

1. **Hợp nhất Camera – LiDAR – 4D/mmWave Radar & Chống suy giảm thời tiết xấu:**
   - *OccFusion: Multi-Sensor Fusion Framework for 3D Semantic Occupancy Prediction* (Ming et al., IEEE T-IV / arXiv 2024) — nền tảng 3 nhánh `C+R`, `C+L`, `C+L+R`.
   - *MetaOcc / Doppler-Guided & Reliability-Aware Multi-Modal Occupancy Fusion under Adverse Weather* (2024–2025) & *Evidential Deep Learning for Trustworthy Multi-Sensor Fusion* — cơ sở cho **Frustum-Sector Directional Sensor-Health & Evidential Logit Fusion** kết hợp khử nhiễu Log-Odds theo thời gian.
   - *FlashOCC* (Yu et al., 2024) & *FastOcc* (ICRA 2024) — cơ sở cho kiến trúc Height-to-Channel 2D BEV tốc độ cao (`8.5 ms` CUDA Graph) đi kèm nhánh hiệu chỉnh không gian lớp hiếm (VRU).
2. **Hợp tác Không – Địa (Drone + Xe ADAS) & Bản đồ Thời gian thực 6-DoF:**
   - *UAV3D: A Large-Scale 3D Perception Benchmark for Unmanned Aerial Vehicles* (2024–2025) & *CoHFF / Air-to-Ground Collaborative 3D Semantic Occupancy Prediction* (CVPR/ICRA 2024–2025) — cơ sở cho phép chiếu chuẩn hóa trọng trường `Gravity-Aligned Ground Frame`, chưng cất tri thức chéo góc nhìn (*Cross-View Teacher-Student Distillation*) và hợp nhất Log-Odds xóa điểm mù che khuất.
   - *Voxblox / Ring-Buffered Toroidal 3D Occupancy Mapping* (Oleynikova et al., ETH Zurich) — cơ sở cho lưới trượt $O(1)$ theo chuyển động liên tục của Drone/Xe và tích hợp tia 3D SIMD.
3. **Dự báo 4D Occupancy, Continuous 3D Gaussians & Bổ sung Vận tốc Đa nguồn:**
   - *GaussianWorld: Gaussian World Model for Streaming 3D Occupancy Prediction* (Zuo et al., CVPR 2025) & *GaussianFormer-2* (Huang et al., CVPR 2025) — biểu diễn liên tục tránh nhiễu bậc thang voxel `0.5 m`.
   - *OccProphet: Pushing Efficiency Frontier of Camera-Only 4D Occupancy Forecasting* (ICLR 2025) & *Cam4DOcc* (CVPR 2024) — kiến trúc *Observer–Forecaster* siêu nhẹ dự báo đồng thời chiếm dụng tương lai và trường `Occupancy Flow`.
4. **Tái tạo 4D Ngoại tuyến từ Video có sẵn (Offline Auto-Labeling):**
   - *OccAny: Generalized Unconstrained Urban 3D Occupancy* (Valeo AI, 2025), *OmniRe / DriveStudio* (ICLR 2025 Spotlight), *Depth Anything V2* (NeurIPS 2024) — kết hợp Epipolar Visual Odometry, độ sâu đơn ảnh neo tỉ lệ mặt đường và phân rã 3 lớp (*Nền tĩnh Log-Odds + Xe cứng RTS-Kalman + VRU Gaussians*).
5. **Bảo chứng Bất định Conformal, Kiểm chứng Vật lý & SOTIF VLM:**
   - *Conformal Risk Control (CRC)* (Angelopoulos et al., ICLR 2024) & *$\alpha$-OCC: Hierarchical Conformal Prediction for 3D Occupancy* (2025) — mở rộng bảo chứng độ phủ sang kiểm soát trực tiếp rủi ro bỏ sót vật cản (False-Negative Rate) qua nhiều chân trời dự báo `+0.5s → +1.5s`.
   - *Mobileye RSS* (Shalev-Shwartz et al.) & *ISO 21448 (SOTIF — Safety of the Intended Functionality)* — khung chuẩn công nghiệp ô tô để phân loại ca biên cảm biến và khoanh vùng nguyên nhân lỗi cùng VLM.

---

## 3. Sơ Đồ Kiến Trúc Tổng Thể Pipeline v4 (Phối Hợp Đa Thuật Toán Không Xung Đột)

```mermaid
flowchart TD
    subgraph S0["Tầng 0: Đa Nguồn Dữ Liệu, Mô Phỏng Thời Tiết & Truyền Thông Drone Chịu Lỗi"]
        IN_NUS["nuScenes Multi-Sensor & Part-1 Holdout<br/>6 Cam + LiDAR + 5 Radar + CenterPoint Boxes"]
        IN_CORR["Physics Adverse-Weather Engine (In-RAM)<br/>Mưa s1-s3 | Sương | Đêm | Mất Cam/LiDAR | Drift 2°"]
        IN_DRN["Drone 6-DoF Live Stream & Dynamic 4D Flight Sim<br/>MTU-Safe Chunking (<=1.2KB) + 2D Cross-Tick FEC<br/>+ 150ms SLERP/Gyro Deskew + Kinematic Drop Extrapolation"]
        IN_VID["Offline Video Có Sẵn (.mp4 / Clip Xe hoặc Drone)"]
    end

    subgraph S1["Tầng 1: Biểu Diễn Không Gian Trượt O(1), Khởi Tạo Bản Đồ 3 Nhịp & Self-Diagnosing Fusion"]
        ROLL["Alg 1A: Gravity-Aligned RANSAC/Kalman Ground<br/>+ Toroidal Rolling-Origin Voxel Memory (di chuyển không giới hạn)"]
        T0["Alg 1B: Tier-0 C++ AVX2/SIMD Ray-Carving & Radar Seed (~1.5-5 ms)<br/>Khởi tạo tức thì vùng trống / vật cản ngay gói tin đầu tiên"]
        T1["Alg 1C: Tier-1 StreamNet3D-v13 CUDA Graph (~8.5-12 ms, >=10 Hz)<br/>Orthogonal Chromatic-Height Packing x[0:4] + 16-Plane grid_sample<br/>+ Cross-View UAV Adapter + Triton Fused VRU Head"]
        T2["Alg 1D: Tier-2 Async Keyframe OccFusion (CR / CL / CLR) + CenterPoint<br/>Vectorized Scatter-Reduce VFE + Motion-Warped Semantic Log-Odds Prior"]
        ENS["Alg 1E: Frustum-Sector Directional Sensor-Health & Temporal Log-Odds Ensemble<br/>Cắt trọng số theo hình quạt từng Camera + Khử nhiễu sọc mưa đa khung"]
    end

    subgraph S1_VID["Nhánh Offline Video 4D Auto-Labeling (Phi Nhân Quả, Đánh Giá Với GT)"]
        V_VO["Alg V1: 2-Stage Epipolar Essential-Matrix VO + Ground-Inlier Metric Scale + Pose-Graph"]
        V_DEP["Alg V2: Plug-in Metric Monocular Depth (Depth Anything V2) + 17-Class Semantic Seg"]
        V_DEC["Alg V3: Sampson Epipolar Motion Seg + Static Log-Odds + Rigid 2-Pass RTS-Kalman + VRU Gaussians"]
    end

    subgraph S2["Tầng 2: Dự Báo 4D Occupancy & Trường Vận Tốc Đa Nguồn (Khắc Phục Mù Tiếp Tuyến Radar)"]
        F_RAD["Alg 2A: Dual-Sigma Coherent Radar Doppler<br/>(sigma=1.9 cho trường Flow + sigma=1.55 cho bằng chứng Cảnh báo)"]
        F_TAN["Alg 2B: Cross-Frame BEV Phase/Centroid Matcher + Hungarian-Kalman Tracklets<br/>(Khôi phục vận tốc tiếp tuyến v_perp khi xe/VRU cắt ngang 90°)"]
        F_GRU["Alg 2C: Speed-Binned FlowGate + Micro-ConvGRU Residual + CTRV 3D Dynamic Gaussians<br/>+ C++ Native Multi-Horizon Forecast (0.5s / 1.0s / 1.5s)"]
    end

    subgraph S3["Tầng 3: 7 Chốt Kiểm Chứng Hình Học - Vật Lý Xác Định (100% Code CPU/C++, Tách Biệt AI)"]
        G1["3A: 3D Slant & Horizontal Ray-Casting Ghost Check"]
        G2["3B: Gravity-Aligned Ground & Floating Artifact Check"]
        G3["3C: Cross-Modal 3D Box <-> Occupancy <-> Radar Doppler Check"]
        G4["3D: Class Kinematic Speed/Turn-Rate Bounds & Static-Zero-Flow"]
        G5["3E: Dual Extrinsic Drift Check (Sobel Depth-Edge + IMU Mount Quaternion)"]
        G6["3F: Multi-Witness Conservative Evidence Filter (confirmed <= raw)"]
        G7["3G: Temporal Persistence & Impossible-Flicker Anomaly Check"]
    end

    subgraph S4["Tầng 4: Độ Bất Định Hiệu Chuẩn Đa Chân Trời & Bảo Chứng Conformal Risk Control"]
        U1["Alg 4A: Class-Vector / Temperature Scaling (ECE, Brier, NLL)"]
        U2["Alg 4B: Multi-Horizon & Range/Altitude-Stratified Conformal Risk Control (CRC + alpha-OCC)<br/>Bảo chứng FNR <= alpha tại cả t = 0, +0.5s, +1.0s, +1.5s"]
        U3["Alg 4C: Aleatoric Entropy + Zero-Cost Cross-Tier Epistemic JSD (Seed vs Student vs Teacher)"]
    end

    subgraph S5["Tầng 5: Trường Rủi Ro 4D Đa Góc Nhìn (Chỉ Phân Tích, Không Điều Khiển)"]
        R1["Alg 5A: Oriented Ego-Footprint Corridor TTC / PET"]
        R2["Alg 5B: Mobileye RSS Longitudinal/Lateral Safety Envelopes"]
        R3["Alg 5C: Conformal-Inflated Occlusion-Shadow Risk & Drone Overwatch Blind-Spot Gain"]
        R4["Alg 5D: Counterfactual Multi-Trajectory What-If Safety Probe"]
    end

    subgraph S6["Tầng 6: Khai Thác Ca Khó SOTIF, Quy Kết Đa Cảm Biến, VLM & OEM Decision Lab"]
        M1["Alg 6A: Cross-Lab Hard-Case Aggregator + Leave-One-Modality Counterfactual Attribution"]
        M2["Alg 6B: Fact-Checked VLM Root-Cause Assistant (OpenAI GPT Vision)<br/>Đối chiếu chéo phát biểu VLM với 7 cờ vật lý xác định"]
        M3["Alg 6C: Executable ODD Regression Scenario Cards + OEM Cost-Latency-Safety Pareto Matrix"]
        M4["Alg 6D: Zero-Copy Shared-Memory Live Stream & Engineer -> Reviewer SHA-256 Sign-off"]
    end

    IN_NUS & IN_CORR --> T1 & T2
    IN_DRN --> ROLL --> T0 & T1
    IN_DRN -. "Keyframe async" .-> T2
    T0 & T1 & T2 --> ENS

    IN_VID --> V_VO --> V_DEP --> V_DEC

    ENS & V_DEC --> F_RAD & F_TAN --> F_GRU

    F_GRU --> G1 & G2 & G3 & G4 & G5 & G6 & G7
    F_GRU --> U1 --> U2 & U3

    G1 & G2 & G3 & G4 & G5 & G6 & G7 & U2 & U3 --> R1 & R2 & R3 & R4
    R1 & R2 & R3 & R4 --> M1 --> M2 --> M3 --> M4
```

---

## 4. Chi Tiết Cơ Chế Phối Hợp Đa Thuật Toán (Đảm Bảo 0% Xung Đột)

### 4.1. Tổ hợp 1: Nâng cấp `StreamNet3D` cho Góc Nhìn Drone & Bản Đồ Trượt Liên Tục (Tầng 0 & Tầng 1)
Hiện tại `LiftGraph` (`tools/drone_stream/capture.py`) đang để trống `x[0:4] = 0` và nén 16 tầng RGB thành 1 số vô hướng `x[21]`. Chúng ta phối hợp **4 thuật toán trực giao** mà vẫn giữ nguyên kiến trúc 24 kênh và tốc độ CUDA Graph `~8.5 ms`:
1. **Orthogonal Chromatic-Height Feature Packing vào `x[0:4]`:**
   - `x[0]`: Tương phản màu đối kháng trung bình có trọng số điểm $(R - G)$ (phân biệt rõ xe cộ/cọc tiêu đỏ-vàng với thảm thực vật xanh từ góc nhìn trên cao).
   - `x[1]`: Tương phản màu $(B - 0.5(R+G))$ (phân biệt mặt đường nhựa xám/bóng râm với vạch kẻ/thân xe).
   - `x[2]`: Độ lệch chuẩn màu dọc theo cột chiều cao $z$ (*Vertical Color Variance* — phân biệt cột/tòa nhà/xe cao với mặt đất phẳng dù chưa có đủ tia LiDAR dày).
   - `x[3]`: Cô-sin góc tới tia nhìn chuẩn hóa $\cos\theta_{\text{ray}}$ và độ cao tương đối của Drone $h_{\text{AGL}} / 50\text{ m}$ (cung cấp ngữ cảnh hình học góc nhìn trực tiếp cho mạng).
   - **Tại sao không xung đột với checkpoint cũ?** Khi khởi tạo `Zero-Init Cross-View Input Gate` (nhân `x[0:4]` với hệ số học $\boldsymbol{\gamma}$ khởi tạo bằng `0`), ở bước 0 mạng cho đầu ra **khớp tuyệt đối 100% bit-for-bit** với `Student v12d`, sau đó chỉ học phần bù cải thiện `mIoU` trên góc nhìn xiên từ Teacher `OccFusion`!
2. **Toroidal Rolling-Origin Voxel Grid (`SE(2)` Integer-Cell Shift):**
   - Khi tâm Drone hoặc Xe dịch chuyển quá một bước lưới $\Delta x, \Delta y = k \cdot 0.5\text{ m}$ ($|k| \ge 1$), bộ nhớ `self.memory` trượt chỉ số nguyên $(\Delta i, \Delta j)$ và xóa sạch các lát biên mới bước vào tầm nhìn `100m × 100m` — **không nội suy làm nhòe cạnh voxel**, cho phép bay khảo sát đường dài bất kỳ với bộ nhớ hằng số `2.56 MB`!
3. **Motion-Warped Semantic Teacher Injection:**
   - Khi `AsyncTeacher` trả về bản đồ phân bố 17 lớp sau độ trễ $\Delta t_{\text{teacher}} \in [0.2\text{s}, 1.5\text{s}]$, các voxel thuộc lớp tĩnh được cộng thẳng vào bộ nhớ Log-Odds 17 lớp, còn các voxel thuộc lớp động (`DYNAMIC_CLASS_IDS`) được **dịch chuyển trước theo trường vận tốc `FlowGate` một đoạn $\mathbf{v} \cdot \Delta t_{\text{teacher}}$** rồi mới hòa trộn — ngăn chặn hoàn toàn hiện tượng "bóng ma quá khứ" của xe đang chạy!
4. **2D Cross-Tick Sliding-Window FEC + MTU Micro-Chunking cho Đường Truyền Drone:**
   - Tách gói điểm nén nhị phân (`float16/int16` lượng tử hóa `1 cm` giảm thêm **50% băng thông** so với `float64` hiện tại trong `network.py`!) thành các datagram `≤ 1.200 B` (an toàn với mọi MTU Wi-Fi/4G/5G thực tế, không phân mảnh IP), kèm **Parity Ngang (cùng tick $t$) + Parity Chéo (giữa tick $t-1$ và $t$)** giúp khôi phục ngay cả khi rớt cụm 2–3 gói liên tiếp!

---

### 4.2. Tổ hợp 2: Frustum-Sector Directional Sensor-Health & Temporal Log-Odds Fusion (Giải quyết trọn vẹn `cam_front_drop` & `rain_s3`)
Thay vì lấy trung bình chất lượng toàn mặt phẳng 360° như `_gate()` trong `tools/corruption/health_v33.py`, chúng ta kết hợp **3 tầng lọc bổ trợ**:
1. **Per-Frustum Azimuth-Range Quality Map $Q_m(x, y)$:**
   - Ánh xạ từng ô BEV $(x, y)$ về đúng camera số $c \in \{1..6\}$ nhìn thấy ô đó. Nếu `CAM_FRONT` bị tối đen (`cam_front_drop`), bị lóa nắng hay dính giọt nước cục bộ, chỉ riêng hình quạt `±35°` phía trước bị hạ trọng số nhánh phụ thuộc camera (`CR`), chuyển quyền quyết định hình quạt đó cho `CL / CLR`, trong khi `300°` xung quanh vẫn giữ nguyên sức mạnh hợp nhất đủ 3 chuyên gia!
2. **Dempster-Shafer / Dirichlet Conflict-Aware Pooling:**
   - Đo độ xung đột cục bộ $\kappa(x,y,z)$ giữa 3 chuyên gia `CR`, `CL`, `CLR`. Khi sọc mưa nặng (`rain_s3`) làm `CR` dự đoán nhiễu ngược hẳn với `CL` và `CLR`, hệ số xung đột tự động triệt tiêu ảnh hưởng của chuyên gia ngoại lai (*outlier expert*) tại đúng voxel đó.
3. **3-Frame SE(3)-Warped Temporal Log-Odds Clutter Filter:**
   - Tích lũy logits đã hiệu chuẩn qua cửa sổ nhân quả 3 frame $(t-2, t-1, t)$ trên hệ tọa độ neo. Nhiễu tán xạ hạt mưa (*LiDAR rain backscatter*) xuất hiện ngẫu nhiên không tương quan giữa các frame nên bị triệt tiêu nhanh theo hàm mũ, trong khi mặt đường, công trình và phương tiện thật (được bù vận tốc) được củng cố vững chắc.

---

### 4.3. Tổ hợp 3: Dự Báo 4D & Khắc Phục "Điểm Mù Vận Tốc Tiếp Tuyến" Của Radar
Radar chỉ đo được hình chiếu vận tốc dọc theo tia nhìn $v_r = \mathbf{v} \cdot \hat{\mathbf{r}}$. Khi xe máy hoặc người đi bộ băng ngang ngã tư vuông góc với tia nhìn ($\mathbf{v} \perp \hat{\mathbf{r}}$), Radar đo $v_r \approx 0$! Pipeline v4 kết hợp **4 nguồn vận tốc bổ trợ không xung đột**:
1. **Dual-Sigma Coherent Radar (`dual_v12.py`):** Giữ kernel rộng `σ = 1.9` cho trường vận tốc mượt và kernel hẹp `σ = 1.55` làm nhân chứng biên cảnh báo an toàn (đã chứng minh giảm từ 26 xuống 22 FN).
2. **Cross-Frame BEV Connected-Component / Phase Matcher ($t-1 \to t$):** Đối sánh tâm và hình dạng cụm đối tượng động đã bù chuyển động bản thân trong hai khung liên tiếp (`100 ms` hoặc `500 ms`) để đo trực tiếp vector dịch chuyển đầy đủ $(v_x, v_y)$, **bù chính xác thành phần tiếp tuyến $\mathbf{v}_\perp = \mathbf{v}_{\text{track}} - (\mathbf{v}_{\text{track}}\cdot\hat{\mathbf{r}})\hat{\mathbf{r}}$** nơi Radar bị mù hình học!
3. **Hungarian-Kalman 3D Object Tracker (`tracking.py` + `CenterPoint`):** Cung cấp vận tốc làm mượt Kalman và vận tốc góc $\omega$ cho các đối tượng có hộp 3D (`mAP`, `NDS`).
4. **Speed-Binned `FlowGate` + Continuous CTRV 3D Gaussians + Micro-ConvGRU Residual:** `FlowGate` chọn tổ hợp lồi tối ưu theo từng dải tốc độ; các cụm động trượt liên tục theo mô hình CTRV Gaussian (không bị giật bậc thang `0.5 m`) và được C++ kernel (`last_horizon.cpp` mở rộng cho vector 2D đầy đủ) kết xuất ra 3 chân trời `+0.5s, +1.0s, +1.5s` trong `< 2 ms`!

---

### 4.4. Tổ hợp 4: Offline Video 4D Auto-Labeling Có Kiểm Định Định Lượng Với Ground Truth
Khắc phục tỷ lệ rớt PnP `7/15` của `tools/video_offline/metric_v3.py`:
1. **Bước 1 — Epipolar Geometry không giả định mặt đất phẳng:** Dùng `RANSAC Essential Matrix` (`cv2.findEssentialMat`) kết hợp kiểm tra luồng quang học thuận-nghịch trên toàn ảnh để tách điểm tĩnh (*epipolar inliers*) khỏi vật thể đang di chuyển (*Sampson epipolar error > threshold*), từ đó lấy chính xác ma trận quay 3D $\mathbf{R}_{t-1 \to t}$ và hướng tịnh tiến đơn vị $\hat{\mathbf{t}}$.
2. **Bước 2 — Neo tỉ lệ mét (*Metric Scale Recovery*) & Pose-Graph Smoother:** Chỉ dùng các điểm inlier nằm trong vùng mặt đường phía dưới (hoặc độ cao bay AGL của Drone) để giải hệ số tỉ lệ $s = \|\mathbf{t}\|$ có lọc trung vị trượt — loại bỏ hoàn toàn lỗi giả định tòa nhà/xe cộ nằm ở $z=0$!
3. **Bước 3 — Foundation Depth & 17-Class Semantic Plug-in + Đánh giá trực tiếp trên `nuScenes` GT:** Hỗ trợ chạy tự động mô hình nhẹ (`Depth Anything V2 Small` + `SegFormer-B0` / `YOLO11-Seg` khi có trong môi trường, hoặc chế độ hình học đa lớp nâng cấp khi chạy thuần CPU), sau đó **đối chiếu định lượng trực tiếp với `ego_pose` thật (ATE/RPE) và `SurroundOcc` GT trong vùng frustum camera** để báo cáo đồ án có bảng số liệu thật 100% cho nhánh Offline Video!

---

### 4.5. Tổ hợp 5: 7 Chốt Vật Lý CPU, Multi-Horizon Conformal Risk Control & SOTIF VLM Attribution
1. **7 Chốt Kiểm Chứng Xác Định (`3A–3G`):** Bổ sung chốt **`3G` Temporal Mass & Flicker Check** (phát hiện vật cản lớn xuất hiện/biến mất phi vật lý trong 1 nhịp giữa vùng thông thoáng mà không có lối vào từ biên hay từ vùng khuất bóng) vào bộ 6 chốt sẵn có (`3A` Ray, `3B` Gravity/Float, `3C` Box↔Occ↔Radar, `3D` Kinematics, `3E` Sobel + IMU Mount Drift, `3F` Conservative Multi-Witness Support).
2. **Multi-Horizon Conformal Risk Control (`CRC` tại $t = 0, +0.5\text{s}, +1.0\text{s}, +1.5\text{s}$):** Hiệu chuẩn trên tập cảnh thực tách biệt (*scene-disjoint calibration split*, thay thế hoàn toàn bảng tổng hợp tạm trong `EVAL_DRONE_V3.md`), kèm **Zero-Cost Cross-Tier Epistemic JSD** đo độ bất đồng giữa `Tier-0 Geometric Ray Seed`, `Tier-1 StreamNet3D` và `Tier-2 Teacher`.
3. **Leave-One-Modality Attribution + Fact-Checked VLM + OEM Pareto Matrix:**
   - Tự động tính điểm đóng góp/gây lỗi của từng cảm biến ($\Delta\text{IoU}, \Delta\text{Risk}$ giữa `CR`, `CL`, `CLR` và `Car vs Car+Drone`) rồi đính kèm vào gói bằng chứng gửi `OpenAI GPT Vision`.
   - Bộ kiểm tra hậu nghiệm đối chiếu từng nhận định của VLM với 7 cờ vật lý CPU (gắn nhãn `verified_by_physics_guard` hoặc `unverified_hypothesis`) trước khi đưa lên bảng duyệt **Engineer → Reviewer** và xuất **Bảng Ma Trận Quyết Định Phần Cứng Cho Hãng Xe ADAS (OEM Pareto Matrix: Cost Tier vs IoU/mIoU vs mAP vs Flow ADE/FDE vs Weather Drop vs Latency/VRAM)**.

---

## 5. Lộ Trình Triển Khai Nâng Cấp Gọn, Sạch, Không Phá Vỡ Baseline (`5 Gói v4`)

Để giữ nguyên 100% tính ổn định của các bản `v3.5` và `v12d` đã đạt kiểm thử 30 phút, mọi nâng cấp sẽ được xây dựng theo kiểu **module mở rộng có cờ bật/tắt rõ ràng và kiểm thử đối chứng trước–sau**:

- **Gói v4-1 (Sensor-Health Fusion v4 — Thắng trọn 6/6 kịch bản thời tiết & hỏng cảm biến):** Triển khai `Frustum-Sector Directional Evidential Gating` + `3-Frame SE(3) Temporal Log-Odds Denoising` + `3-Expert Epistemic JSD`, đánh giá đối chứng công bằng với `Frozen`, `v3.1` và `v3.3` trên tập cảnh độc lập Part-1.
- **Gói v4-2 (Drone & Live Stream v4 — `x[0:4]` Chromatic-Height Adapter, Rolling Grid, 2D Cross-Tick FEC & Dynamic 4D Flight Sim):** Triển khai đóng gói màu-chiều cao vào 4 kênh trống `x[0:4]`, bản đồ trượt Toroidal $O(1)$, mã sửa lỗi xóa 2 chiều `2D-FEC` gói `≤ 1.200 B` chống mất cụm, và bộ mô phỏng Drone bay trên **chuỗi cảnh động nhiều frame** + IPC bộ nhớ chia sẻ chống nghẽn khi tải nền cùng mức ưu tiên.
- **Gói v4-3 (4D Tangential-Aware Multi-Source Flow):** Hợp nhất vận tốc tiếp tuyến từ `Cross-Frame BEV Matcher + Kalman Tracklets` với `Dual-Sigma Radar` + `FlowGate` + `CTRV 3D Gaussians` để xóa điểm mù cắt ngang $90^\circ$ của Radar.
- **Gói v4-4 (Offline Video 4D v4 — Epipolar-First VO + Metric GT Evaluation):** Nâng cấp `metric_v3.py` sang `Essential-Matrix Epipolar VO + Ground Scale Anchor` (khắc phục lỗi rớt 7/15 cặp PnP), hỗ trợ plug-in Depth/Semantic và bổ sung script chấm điểm định lượng sai số quỹ đạo (ATE/RPE) & Frustum Occupancy IoU với dữ liệu thật `nuScenes`.
- **Gói v4-5 (Multi-Horizon Conformal Risk Control, Chốt 3G, Cross-Lab SOTIF VLM Attribution & OEM Pareto Dashboard):** Hiệu chuẩn Conformal thật cho cả 4 mốc thời gian `0s → 1.5s`, nối toàn bộ ca khó từ `Urban Lab + Stress-Test + Drone` về bộ quy kết cảm biến + VLM có kiểm chứng sự thật và bảng tổng hợp OEM trên Web Viewer.
