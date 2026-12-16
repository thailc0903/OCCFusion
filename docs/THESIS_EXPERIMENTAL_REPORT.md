# Báo cáo Thực nghiệm & Kiến trúc Hệ thống: RAV25 4D Occupancy Fusion Lab (Pipeline v2 — 2025–2026)

> **Phạm vi & Ràng buộc An toàn:** Hệ thống chỉ phục vụ **phân tích dữ liệu, kiểm chứng hình học – vật lý và mô phỏng ngoại tuyến (offline/simulation)**, **không điều khiển xe thực tế**. Toàn bộ chẩn đoán của VLM (OpenAI GPT Vision) chỉ mang tính trợ lý nháp và bắt buộc đi qua quy trình phê duyệt **Engineer → Reviewer**.

---

## 1. Kiến trúc tổng thể đa thuật toán (5 Giai đoạn bổ trợ không xung đột)

```mermaid
flowchart TD
    A["Multi-Sensor Input<br/>6 Camera + LiDAR + 5 Radar (nuScenes)"] --> B["Tầng 1: 3-Config Fusion & Stress-Test<br/>C+R / C+L / C+L+R + Adaptive Log-Odds Ensemble"]
    A --> C["Tầng 5B: Online Fast-Init Runtime<br/>Cached-CSR + FP16 + Streaming State"]
    V["Raw Video (.mp4 / Images)"] --> D["Tầng 5A: Offline Video 4D Reconstructor<br/>Depth Lifting + Log-Odds + 2-Pass RTS-Kalman"]
    B --> E["Tầng 2: 4D Temporal Occ + Multi-Source Flow<br/>SE(3) Prior + 2-of-3 Consensus + 3D Gaussians + ConvGRU"]
    E --> F["Tầng 3: 5-Check CPU Physics Guard<br/>3A Ray-Cast | 3B Float | 3C Box↔Occ | 3D Kinematic | 3E Drift"]
    E --> G["Tầng 4: Calibrated UQ<br/>Temperature Scaling + alpha-OCC Conformal + Entropy/JSD"]
    F --> H["Tầng 5: 4D Risk Field<br/>TTC + Mobileye RSS + Occlusion Shadow + What-If Probe"]
    G --> H
    H --> I["Tầng 6: 5-Axis Hard-Case Miner + OpenAI GPT Vision<br/>Top-K Corner Cases -> 6-Cam Montage -> ODD Regression Cards"]
    I --> J["RAV25 Web Viewer (Engineer -> Reviewer Sign-off)"]
```

- **Môi trường thực nghiệm:** Windows 11 + WSL2 Ubuntu 22.04, GPU **NVIDIA GeForce RTX 3050 Laptop (4 GB VRAM)**, Python 3.10 (`rav25`), `nuScenes v1.0-mini` (147 `mini_train` windows / 26 `mini_val` windows tách biệt cảnh tuyệt đối) + `SurroundOcc` GT + `CenterPoint`.
- **Tính toàn vẹn baseline:** Toàn bộ file lõi `occfusion/*.py`, `configs/OccFusion.py`, `work_dirs/*` và `work/viewer/viewer.sqlite3` được giữ nguyên 100% SHA-256.

---

## 2. Kết quả Thực nghiệm Định lượng (5 Giai đoạn)

### 2.1. Giai đoạn 1 — Dự báo 4D Occupancy & Multi-Source Flow (`temporal_4d_v2`)

So sánh trên toàn bộ **26 cửa sổ `mini_val`** (tầm dự báo `+0.5s`, `+1.0s`, `+1.5s`, **105/105 unit tests pass**):

| Mô hình / Tầng | Mean IoU (%) | Mean mIoU (%) | mIoU +0.5s / +1.0s / +1.5s (%) | Dyn EPE (m/s) | Overall ADE / FDE (m) | Moving ADE / FDE (m) | Static EPE (m/s) | Độ trễ 4D Head |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `persistence_v1` (baseline tĩnh) | 43.62 | 19.94 | 21.00 / 19.73 / 19.09 | 0.607 | 0.552 / 0.815 | 2.115 / 3.156 | 0.000 | — |
| `kinematic_prior_v1` (2-of-3 Consensus + 3D Gaussians) | 43.66 | 20.24 | 21.11 / 20.12 / 19.50 | **0.429** (-29.3%) | **0.517 / 0.775** | 1.735 / 2.630 | 0.010 | CPU |
| **`temporal_4d_full_v1` (v2 Full: Prior + ConvGRU)** | **44.32** (+0.70) | **20.40** (+0.46) | **21.13 / 20.32 / 19.76** | **0.462** (-23.9%) | **0.529 / 0.786** | **1.715 / 2.592** (-18.9% / -17.9%) | **0.004** | **74.4 ms** |

**Phân tích:**
- Cổng đồng thuận đa nguồn **Multi-Source Motion Consensus Gate (Box + Radar Doppler + 3-Frame History)** kết hợp **Continuous CTRV 3D Dynamic Gaussians** đã loại bỏ hoàn toàn hiện tượng trôi xe đỗ ở bãi đỗ `scene-0916` (giảm Overall ADE từ `1.117 m` ở bản v1 xuống **`0.529 m`**), đồng thời vượt `persistence_v1` ở cả 3 mốc thời gian tương lai.
- Đầu dự báo 4D chỉ có `2.07M` tham số, đạt độ trễ trung vị **`74.4 ms`** (~13.4 FPS) và đỉnh VRAM huấn luyện `~2.3 GB`.

---

### 2.2. Giai đoạn 2 — Kiểm chứng Vật lý CPU (3A–3E), Hiệu chuẩn Bất định ($\alpha$-OCC) & Trường Rủi ro 4D

Đánh giá trên 26 cửa sổ `mini_val` (tách 13 cửa sổ calibration / 13 cửa sổ held-out evaluation; **100% CPU, tách biệt hoàn toàn với suy luận AI**):

#### A. Hiệu chuẩn xác suất — Temperature Scaling (Alg 4A, `2,079,384` voxels)
| Trạng thái | Nhiệt độ $T$ | ECE ↓ | Brier Top-1 ↓ | NLL Top-1 ↓ | Mean Conf vs Mean Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Trước hiệu chuẩn (Raw OCCFusion) | 1.00 | 0.04758 | 0.05178 | 0.24990 | 98.63% vs 93.87% (overconfident) |
| **Sau hiệu chuẩn (Temperature Scaling)** | **1.65** | **0.01197 (-74.8%)** | **0.04399 (-15.1%)** | **0.15500 (-38.0%)** | **93.74% vs 93.87%** |

#### B. Hierarchical Split Conformal Prediction ($\alpha$-OCC, mục tiêu $1-\alpha = 90.0\%$) & Độ trễ CPU
| Chỉ số | Kết quả đo được | Ghi chú |
| :--- | :---: | :--- |
| Held-out Coverage tổng thể (`13 windows`) | **89.17%** | Sát ngưỡng lý thuyết 90% |
| Held-out Coverage nhóm vật thể động (xe, VRU) | **91.03%** | **Đạt bảo chứng $\ge 90\%$ trên vật thể nguy hiểm** |
| Held-out Coverage hình học (occupied) | **89.79%** | Phục vụ cảnh báo hành lang an toàn |
| Độ trễ CPU: Physics Guard (3A–3E) | **44.58 ms** | 3D DDA Ray-Casting + Float + Cross-Modal + Drift |
| Độ trễ CPU: Conformal UQ (4A–4C) | **26.79 ms** | Temperature + Conformal + Aleatoric/Epistemic |
| Độ trễ CPU: Risk Field (5A–5D) | **19.00 ms** | TTC + RSS + 360-ray Shadow + 3 What-If Corridors |
| **Tổng độ trễ tầng Safety + UQ + Risk** | **90.37 ms** | Phát hiện **8/26** cửa sổ `HIGH_RISK`, ray ghost `10.46%` |

---

### 2.3. Giai đoạn 3 — So sánh 3 cấu hình Fusion (`C+R`, `C+L`, `C+L+R`) & Stress-Test Thời tiết xấu / Trôi lệch

Cả 3 checkpoint đều được load `strict=True` (0 thiếu/thừa tensor: `C+R` 92.6M params / 1610 tensors, `C+L` 126.5M / 1718 tensors, `C+L+R` 148.7M / 1814 tensors). Toàn bộ nhiễu chạy in-RAM có gắn nhãn `input_mode='simulated_corruption'`.

| Kịch bản (`4 mini_val frames`) | `C+R` (IoU / mIoU) | `C+L` (IoU / mIoU) | `C+L+R` (IoU / mIoU) | **`ADAPTIVE_ENSEMBLE`** (IoU / mIoU) | Đánh giá |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`clean`** (dữ liệu thực) | 35.10% / 18.37% | 44.84% / 21.96% | 45.69% / 22.79% | **45.77% / 23.90%** | Vượt `C+L+R` **+1.11% mIoU** |
| **`rain_s2`** (mưa vừa) | 31.32% / 15.17% | 36.14% / 15.83% | 37.55% / 17.58% | **38.75% / 18.25%** | Phục hồi **+1.20% IoU / +0.67% mIoU** |
| **`fog_s2`** (sương mù) | 34.57% / 17.82% | 37.02% / 18.69% | 38.34% / 19.22% | **40.70% / 21.30%** | Radar xuyên sương giúp tăng **+2.36% IoU / +2.08% mIoU** |
| **`cam_front_drop`** (mất cam trước) | 30.57% / 16.51% | 43.36% / 20.19% | 44.52% / 20.74% | **43.93% / 21.93%** | LiDAR giữ hình học; tăng **+1.19% mIoU** |
| **`extrinsic_drift_2deg`** (lệch 2°) | 34.64% / 17.03% | 44.70% / 20.79% | 45.65% / 21.45% | **45.28% / 22.39%** | Tăng **+0.94% mIoU** |
| **`rain_s3`** (mưa cực nặng) | 24.30% / 5.61% | 32.11% / 6.94% | **32.82% / 9.10%** | 30.45% / 7.61% | *Trade-off trung thực:* Mưa quá nặng làm `C+R` tụt mạnh → `C+L+R` đa cảm biến bền nhất |

---

### 2.4. Giai đoạn 4 — Khai thác Ca khó 5 Trục & Trợ lý Chẩn đoán OpenAI GPT Vision

- Quét xác định 26 cửa sổ → xếp hạng **Top-5 Corner Cases** (`scene-0916/f017` điểm `0.640`, `f016` `0.637`, `f015` `0.595`, `scene-0103/f003` `0.590`, `scene-0916/f014` `0.585`).
- Tự động ghép **Montage 6 camera** + cờ vật lý gửi tới **`gpt-4o-mini`** (`~3,500 tokens/case`, chi phí ~\$0.001/ca) → sinh 5/5 chẩn đoán có cấu trúc (`status='vlm_diagnosed'`, `review_status='pending_engineer_review'`) kèm 5 thẻ kiểm thử hồi quy `ODD_REG_01..05`.
- **Ví dụ trích dẫn thực tế (Rank #1 — `scene-0916/f017`):**
  - *Cờ vật lý:* `ray_violation_rate = 14.68%`, `floating_voxels = 12`, `nominal_min_ttc = 0.5s`, `max_shadow_risk = 0.656`.
  - *Chẩn đoán GPT Vision:* *"High collision corridor risk due to heavy occlusion and floating dynamic artifacts leading to physics violations."*
  - *Checklist cho Engineer:* (1) Kiểm tra hiệu chuẩn & đồng bộ cảm biến; (2) Đánh giá thuật toán xử lý che khuất; (3) Soát lại chỉ số rủi ro đô thị.

---

### 2.5. Giai đoạn 5 — Offline Video 4D Reconstructor & Online Fast-Init Cached-CSR Runtime

| Chế độ | Kịch bản đo | Thời gian / Độ trễ | Peak VRAM | Ghi chú kỹ thuật |
| :--- | :--- | :---: | :---: | :--- |
| **Phase 5A — Offline Video 4D** | 16 frames `scene-0103` (`CAM_FRONT`) | **0.504 s** (tổng 16 frames) | CPU | 1,557 voxel tĩnh + 285 voxel đường + 16 3D Gaussians làm mượt bằng **RTS-Kalman 2 chiều** |
| **OccFusion FP32 gốc** | 1 frame nuScenes mini | ~31,000 ms | ~5,318 MB | Dựng lại ma trận thưa CSR mỗi frame |
| **Phase 5B — Cold Frame (`f03`)** | Frame đầu tiên (build CSR cache) | 13,898 ms | 5,318 MB | Khởi tạo cache CSR 1 lần cho cả rig |
| **Phase 5B — Warm Online (`f04–f08`)** | Streaming Cached-CSR + FP16 | **2,250 – 2,347 ms** | **2,198 MB** | **Tăng tốc 5.92x (vs cold) / ~13.2x (vs gốc), giảm 58.7% VRAM**, 0 sửa đổi `occfusion/*.py` |

---

## 3. Liên kết đầy đủ các Artifact thực nghiệm
- [temporal_4d_report.json](file:///D:/New%20folder/OCCFusion/work/forecasting/temporal_4d_v2/temporal_4d_report.json)
- [safety_uq_report.json](file:///D:/New%20folder/OCCFusion/work/forecasting/safety_uq_v1/safety_uq_report.json)
- [robustness_report.json](file:///D:/New%20folder/OCCFusion/work/stress_test/fusion_robustness_v1/robustness_report.json)
- [hard_cases_report.json](file:///D:/New%20folder/OCCFusion/work/mining/hard_cases_v1/hard_cases_report.json)
- [regression_scenario_cards.json](file:///D:/New%20folder/OCCFusion/work/mining/hard_cases_v1/regression_scenario_cards.json)
- [reconstruction_report.json](file:///D:/New%20folder/OCCFusion/work/video_offline/demo_4d_v1/reconstruction_report.json)
- [online_benchmark_report.json](file:///D:/New%20folder/OCCFusion/work/online_stream/fast_init_benchmark_v1/online_benchmark_report.json)
