# Phase 1 — 4D Temporal Occupancy & Multi-Source Occupancy Flow

Mốc này triển khai **Tầng 2 (4D Temporal Fusion & Multi-Source Occupancy Flow)** trong bản kiến trúc đã duyệt, nối tiếp ngay sau khi hoàn tất cache `mini_train` (`147` train windows / `26` val windows tại `work/forecasting/training_readiness_after_cache_v1`).

## 1. Các thuật toán bổ trợ không xung đột trong Phase 1

1. **Alg 2A — SE(3) Ego-Motion Warping & Multi-Frame Static Log-Odds Decay Prior** ([kinematic_priors.py](../tools/forecasting/kinematic_priors.py)):
   - Đưa 3 khung lịch sử $(-1.0\text{s}, -0.5\text{s}, 0\text{s})$ về hệ tọa độ `LIDAR_TOP` tại anchor $t_0$ bằng phép biến đổi cứng SE(3).
   - Củng cố phân phối log-odds của các lớp tĩnh (`driveable_surface`, `sidewalk`, `terrain`, `manmade`, `vegetation`) qua chuỗi thời gian mà không làm nhòe vật thể động.
2. **Alg 2C — Causal Multi-Source Velocity Anchor (`CenterPoint Box` + `Radar Doppler` + `History Cluster`)** ([kinematic_priors.py](../tools/forecasting/kinematic_priors.py)):
   - Hợp nhất có trọng số độ tin cậy từ 3 nguồn nhân quả ($\le t_{\text{anchor}}$, **không** chạm tới dữ liệu tương lai hay GT):
     - Vận tốc box 3D `[vx, vy]` từ `CenterPoint` (khi có bản lưu detection hợp lệ).
     - Vận tốc hướng tâm bù chuyển động ego `[vx_comp, vy_comp]` từ các sweep `Radar` thực tế đã kiểm chứng.
     - Vận tốc đối sánh cụm đối tượng động trên chuỗi lịch sử occupancy đã căn chỉnh SE(3).
   - Dịch chuyển (advect) phân phối log-odds và vector flow của các voxel động tới các chân trời $+0.5\text{s}, +1.0\text{s}, +1.5\text{s}$.
3. **Alg 2B — Learned BEV-Collapsed Multi-Scale Residual ConvGRU Dual-Head (`Temporal4DOccFlowNet`)** ([temporal_model.py](../tools/forecasting/temporal_model.py)):
   - Kiến trúc nhẹ (~1.6M tham số, < 1 GB VRAM trên RTX 3050 4GB), nén chiều cao $Z=16$ vào kênh BEV (`FlashOCC`-style), bước qua `ConvGRU` nhân quả (`Tesla`-style streaming state) + `Multi-Scale 2D UNet (200↔100↔50)` và hai nhánh đầu ra khởi tạo bằng 0 (`zero-init residual`) cộng trực tiếp lên Prior `2A + 2C`.
4. **Deterministic 3D GT Flow & Trajectory Evaluator (`EPE / ADE / FDE`)** ([flow_gt.py](../tools/forecasting/flow_gt.py)):
   - Xây dựng nhãn vận tốc 3D thực tế và quỹ đạo thực thể động từ chuỗi `sample_annotation` liên kết qua `instance_token` của nuScenes trong hệ `LIDAR_TOP` tại anchor $t_0$.
   - Tách riêng `dynamic_valid_mask` và `static_valid_mask`; tính gộp chính xác **Occupancy IoU**, **Semantic mIoU (16 lớp)**, **Dynamic/Static/Overall EPE (m/s)**, và **ADE / FDE (m)**.

## 2. Chạy trên WSL bằng một lệnh

Từ đúng canonical path trên WSL:

```bash
cd '/mnt/d/New folder/OCCFusion'
bash tools/run_phase1_temporal_4d.sh
```

Lệnh trên sẽ:
1. Chạy toàn bộ unit tests mới (`test_temporal_4d_flow.py`) + 3 bộ test hồi quy cũ (`test_forecasting.py`, `test_temporal_training_readiness.py`, `test_temporal_cache_generation.py`).
2. Huấn luyện `Temporal4DOccFlowNet` trên **147 `mini_train` windows** (tuyệt đối không chạm `mini_val` trong lúc train).
3. Đánh giá đối chứng **3 cấu hình** trên cùng **26 `mini_val` windows**:
   - `persistence_v1` (đối chiếu khớp tuyệt đối ma trận nhầm lẫn với bản lưu `work/forecasting/persistence_v1`)
   - `kinematic_prior_v1` (`Alg 2A + 2C`, không mạng nơ-ron)
   - `temporal_4d_full_v1` (`Alg 2A + 2B + 2C`, kết hợp đầy đủ)
4. Kiểm chứng độc lập GT tương lai (đổi GT tương lai trong RAM không làm đổi SHA-256 dự báo), đo latency GPU (ms) & VRAM, và xuất biểu đồ trực quan BEV + vector trường vận tốc tại `work/forecasting/temporal_4d_v1/examples/`.
