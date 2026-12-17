# Kiểm thử và đánh giá RAV25

Kết quả mới nhất có trong [báo cáo trước và sau tối ưu](EVAL_URBAN_2026-12-16.md) và [JSON đối chiếu](EVAL_URBAN_2026-12-16.json). Đã đạt 2.299 ca pytest chính, 28 ca Playwright và 5 luồng Chromium riêng.

Từ PowerShell ở thư mục gốc có thể gọi trực tiếp
`wsl.exe --exec bash tools/run_test_suite.sh quick`. Đổi `quick` thành `mini`
để đánh giá nuScenes bằng môi trường model trong WSL.

## Chạy từ WSL

Dùng đường dẫn canonical của checkout chứa dữ liệu. Mỗi lượt tạo thư mục
`work/test-suite-XXXXXX/` mới, in đường dẫn ra terminal và ghi log cùng JUnit XML.
Lệnh trả mã khác 0 nếu có nhóm lỗi. Không cần mở worker, đăng nhập production,
gọi VLM hay huấn luyện lại.

~~~bash
cd '/mnt/d/New folder/OCCFusion'
export RAV25_PYTHON="$HOME/.venvs/rav25/bin/python"
export VIEWER_TEST_PYTHON="$PWD/.venv-web/bin/python"

bash tools/run_test_suite.sh quick
bash tools/run_test_suite.sh mini
bash tools/run_test_suite.sh web
~~~

| Chế độ | Nội dung | Điều kiện |
| --- | --- | --- |
| `unit` | Toàn bộ `tests/`, gồm các test tích hợp hiện có | Python model, pytest, NumPy, PyTorch, MMDetection3D và dependency dự án. Một số test cũ dùng artifact cục bộ. |
| `synthetic` | Đối chiếu công thức bằng dữ liệu nhỏ do test tạo | Python model, NumPy và pytest. Các ca radar dùng nuScenes SDK. |
| `quick` | `unit` rồi `synthetic` | Chế độ mặc định |
| `mini` | `evals/mini_val/`, kiểm tra đầu vào, tính lại chỉ số, đối chiếu báo cáo đã lưu | Dữ liệu và snapshot nêu bên dưới |
| `web` | Toàn bộ backend với SQLite tách biệt, gồm auth, review, export, camera, job, readiness, Pipeline v2 | Python web và các artifact fixture của dự án |
| `ui` | TypeScript và riêng `pipeline-v2.spec.ts` | Node, npm, dependency web, Chromium Playwright và `VIEWER_URL` của frontend QA |
| `all` | `quick`, `mini`, `web`, TypeScript và test dashboard nếu có `VIEWER_URL` | Môi trường của các nhóm trên |
| `e2e` | Build production tách biệt, toàn bộ Playwright ngoại trừ hai job thật, thêm camera, CSRF, detection và bộ sưu tập | Node 24–26, Chromium, Python web, dữ liệu mẫu và hai cổng 3018, 8018 trống |
| `e2e-gpu` | Như `e2e` và thêm hai lần chạy GPU từ trình duyệt, mỗi profile một job | GPU trống, checkpoint và profile đã cấu hình |
| `gpu` | Online FP16, detection, occupancy FP32, temporal CPU và CUDA, stress ba cấu hình, đối chiếu báo cáo | Máy có CUDA và đầy đủ dữ liệu, có thể mất vài giờ |
| `audit-gpu` | Đọc lại kết quả một lượt GPU mà không chạy inference | Biến `RAV25_GPU_OUTPUT` trỏ đến thư mục kết quả |

Trên WSL, dùng Node 24–26 và dependency theo `web/frontend/package-lock.json`.
Riêng `pipeline-v2.spec.ts` dùng API giả lập trong trình duyệt. `ui` chỉ chạy
spec này trên một frontend có sẵn. Dùng `e2e` để chạy các nhóm tích hợp.

~~~bash
VIEWER_URL=http://127.0.0.1:3007 bash tools/run_test_suite.sh ui
VIEWER_URL=http://127.0.0.1:3007 bash tools/run_test_suite.sh all
~~~

## Benchmark và E2E đầy đủ

Khi chưa có `work/urban_lab/current`, tạo bản phân tích bằng `URBAN_PUBLISH=1 bash tools/run_urban_lab.sh` trước khi chạy nhóm trình duyệt `urban`. Cả `e2e` và `e2e-gpu` đều bao gồm nhóm này. Người dùng và quyết định duyệt của test chỉ có trong thư mục QA.

~~~bash
bash tools/run_test_suite.sh gpu
bash tools/run_test_suite.sh e2e-gpu
RAV25_GPU_OUTPUT="$PWD/work/evaluation-zibSNw" bash tools/run_test_suite.sh audit-gpu
~~~

Chạy lần lượt để GPU trống khi mở job từ trình duyệt. Hai chế độ có GPU
đều dùng dữ liệu thật và ghi kết quả mới. Lệnh audit dùng lại thư mục chỉ định.
Chỉ cập nhật đường dẫn ở dòng cuối khi có lần đo mới.

`tools/run_next_e2e.py` in đường dẫn `work/next-e2e-*/summary.json` thông qua
thư mục cha. Mỗi nhóm có SQLite, thư mục runs, tài khoản tạm, ảnh và log riêng.
Các nhóm sửa dữ liệu để kiểm tra hash chỉ thao tác trên bản sao. Hai nhóm
`smoke` và `detection-smoke` có thể tạo một job thật mỗi nhóm trên scene-0103
frame 1. Playwright không tự chạy lại khi lỗi. Chạy một nhóm cụ thể bằng
`.venv-web/bin/python tools/run_next_e2e.py --groups review`. Khi tái sử dụng
build, thêm `--frontend <thư-mục-QA-chứa-.next>` và đảm bảo mã giao diện chưa đổi.
Nhóm camera cần bản ghi detection mẫu trong `work/centerpoint-smoke-wyp1nl__/runs`
theo dữ liệu của `tools/check_web_cameras.py`.

Kiểm tra GPU yêu cầu 81 lần dự đoán CenterPoint mới và 79 lần OCCFusion mới,
đúng hai frame đầu thiếu radar, cùng tập token với snapshot và có đối chiếu
EvalMetric. Trạng thái occupancy vẫn là `partial`. Không lấy radar tương lai.
Ngưỡng hồi quy tuyệt đối là 0,0001 cho IoU, mIoU, mAP, NDS và các chỉ số
detection, 0,001 cho sai số chuyển động, 0,05 điểm phần trăm cho ma trận stress.
Đối chiếu thời gian với mẫu gốc của chính lượt đo, không đặt ngưỡng tốc độ
phụ thuộc máy. Thời gian ensemble chỉ đo bước ghép kết quả trên CPU.

Có thể lọc trực tiếp bằng pytest. Khi chạy backend thủ công, đặt
`VIEWER_STATE_ROOT` trước khi import `web.backend.app.main` vì module khởi tạo app
ngay khi import.

~~~bash
"$RAV25_PYTHON" -m pytest -q tests/test_calibration.py tests/test_fusion_stress.py
"$RAV25_PYTHON" -m pytest -q evals/synthetic -k 'epe or rigid'
"$RAV25_PYTHON" -m pytest -q -s evals/mini_val/test_temporal_replay.py
VIEWER_STATE_ROOT="$(mktemp -d "$PWD/work/web-test-XXXXXX")" \
  "$VIEWER_TEST_PYTHON" -m pytest -q web/backend/tests/test_pipeline_v2.py
~~~

## Các nhóm test bổ sung

| Phần | Tệp | Hành vi được kiểm tra |
| --- | --- | --- |
| OCCFusion | `tests/test_model_blocks.py` | C+R, C+L, C+L+R, không lấy GT khi infer, fusion 2D/3D, ASPP, attention, SVFE, head và gradient loss |
| Phase 1 | `tests/test_motion_consensus.py`, `tests/test_temporal_assets.py` | Đồng thuận nguồn, hướng vận tốc, ngưỡng đứng yên, Gaussian, mask loss, cache hỏng, token, thời điểm cắt dữ liệu |
| Phase 2 | `tests/test_physics_risk.py`, `tests/test_calibration.py` | Năm phép kiểm tra vật lý, TTC, RSS, che khuất, ECE, Brier, NLL, entropy, conformal và GT bỏ qua |
| Phase 3 | `tests/test_fusion_stress.py` | Chín kịch bản, seed, bảo toàn dữ liệu đầu vào, cảm biến trống, ensemble đối chiếu tích xác suất có trọng số |
| Phase 4 | `tests/test_mining.py` | Năm thành phần điểm, ngưỡng gắn nhãn, xếp hạng, montage sáu camera, xử lý lỗi VLM, thẻ hồi quy và trạng thái chờ duyệt |
| Phase 5 | `tests/test_video_stream.py` | RTS, video tĩnh/động, xuất NPZ, nguồn dữ liệu giả lập, cập nhật theo thời gian và cache CSR |
| API và trang web | `web/backend/tests/test_pipeline_v2.py`, `web/frontend/e2e/pipeline-v2.spec.ts` | Hai vai trò, truy cập ảnh, báo cáo thiếu/hỏng, API chỉ đọc, đổi tab, định dạng số và đơn vị |
| Eval mô phỏng | `evals/synthetic/` | IoU theo tập hợp, FP/FN/nhầm lớp/ignore cho 16 lớp, phép biến đổi SE(3), rigid flow, quỹ đạo, Doppler và thuộc tính detection |

## Eval dữ liệu thật

Nhóm `mini` yêu cầu dữ liệu nuScenes v1.0-mini, GT SurroundOcc, hai benchmark
trong `work_dirs/`, manifest và cache train/val trong `work/forecasting/`, cùng
các báo cáo và checkpoint Pipeline v2 trong `work/`. Đây là dữ liệu riêng ngoài
Git. Thiếu tệp bắt buộc làm test lỗi. Dùng `synthetic` khi chưa có dataset.

| Tệp trong `evals/mini_val/` | Số ca | Phép đối chiếu |
| --- | ---: | --- |
| `test_baselines.py` | 164 | Kiểm tra từng frame, hash, ghép GT, ma trận nhầm lẫn, tính IoU gộp, chuyển box sang global và chạy lại nuScenes DetectionEval cho mAP, NDS, AP và TP errors |
| `test_camera_projection.py` | 486 | 81 frame × 6 camera. So sánh điểm trong ảnh, tọa độ pixel và độ sâu với chuỗi biến đổi SDK float64 ở hai thời điểm ego pose |
| `test_split_integrity.py` | 173 | Đối chiếu 147 cửa sổ train và 26 cửa sổ validation. Kiểm tra token, cảnh, sai số thời gian, hash đầu vào và GT, thời điểm sensor và pose được dùng |
| `test_temporal_replay.py` | 3 | Dự báo lại persistence, kinematic prior và checkpoint Temporal 4D trên CPU, mỗi tầng đủ 26 cửa sổ × 3 horizon. Tính IoU, mIoU, EPE, ADE và FDE |
| `test_pipeline_reports.py` | 54 | Chạy lại Phase 2, khai thác top 5 với `--no-vlm`, dựng video 16 frame. Kiểm tra 24 hàng benchmark fusion và thống kê online từ báo cáo GPU đã lưu |

**Diễn giải kết quả**

- Occupancy chỉ có 79/81 prediction hợp lệ. Hai frame đầu scene thiếu radar quá
  khứ phải giữ trạng thái lỗi đầu vào. Detection có đủ 81/81 frame. Cả hai đều
  dùng prediction gốc đã lưu, không chạy lại backbone GPU.
- Hai baseline temporal phải khớp từng ô ma trận nhầm lẫn. Đối với checkpoint
  học trên CUDA, sai số tuyệt đối cho phép giữa CPU và báo cáo gốc là `0.0001`
  cho tỷ lệ IoU/mIoU và `0.001` cho EPE (m/s), ADE/FDE (m).
- Phase 2 tách 13 cửa sổ hiệu chuẩn và 13 cửa sổ đánh giá theo chỉ số chẵn/lẻ.
  Các anchor khác nhau nhưng có thể cùng scene và chồng lấn lịch sử. Kiểm tra
  tái lập số đo không đồng nghĩa đạt mục tiêu coverage 90% cho mọi nhóm.
- Chạy bằng script sẽ giữ báo cáo mới trong `replay/safety/` và `replay/mining/`.
  Chạy pytest trực tiếp dùng thư mục tạm. Benchmark đã lưu không bị ghi đè.
- Báo cáo Phase 2 cũ dùng số thứ tự cửa sổ làm số frame. Phase 4 kế thừa lỗi
  này. Dùng `anchor_sample_token` để đối chiếu bản cũ. Báo cáo chạy lại lấy
  `history[-1].frame_index` sau khi xác nhận token. Ca đứng đầu trên snapshot
  hiện tại là `scene-0916`, frame 18. Dashboard đối chiếu SHA-256 của manifest,
  scene và token để hiển thị số frame đúng cho các báo cáo cũ, giữ nguyên file gốc.
- `pytest` có thể ghi cả subtest vào JUnit. Khi thống kê dùng số test chính
  trong dòng tổng kết terminal, tách riêng skip, warning và subtest.

## So sánh FP32, FP16 và nhánh GPU nhẹ

Dùng `run` là thư mục mới của lệnh `bash tools/run_test_suite.sh gpu`. Benchmark FP32 tối ưu bên dưới có cùng tham số và danh sách token với benchmark gốc, có định danh mã nguồn riêng. Kiểm tra đủ cả hai mã thoát và báo cáo tham chiếu. Chỉ chấp nhận mã 2 khi bộ đối chiếu xác minh đúng hai frame thiếu radar.

~~~bash
run="$PWD/work/after-R9XmRA" # Khi tái lập, thay bằng thư mục GPU mới
py="$HOME/.venvs/rav25/bin/python"
rc=0
flock -w 14400 work/inference-worker/gpu.lock "$py" -m tools.urban_lab.fast_benchmark \
  --verify-reference --gt-root data/nuscenes/occ_samples/nuscenes_occ/samples \
  --out-dir "$run/fast-fp32" || rc=$?
if [[ $rc == 0 || $rc == 2 ]]; then
  RAV25_GPU_OUTPUT="$run" "$py" -m pytest -q evals/projection
else
  echo "Benchmark failed ($rc)"
fi
bash tools/run_stream_benchmark.sh
~~~

`tools/run_stream_benchmark.sh` tạo kết quả độc lập và chạy `evals/stream`. Các kiểm tra bao gồm thời điểm camera/radar, tái tính ma trận nhầm lẫn từ nhãn, hash trọng số, trễ hạn, dự báo ba mốc và sai khác nhãn FP16. Tham khảo [hướng dẫn Urban Lab](URBAN_ADAS_LAB.md) về đo thời gian xử lý gói cảm biến.

Để đo ảnh hưởng của bộ nhớ đệm, chạy `tools/benchmark_fusion_robustness.py` với `--release-above-mib 0` và thư mục mới, sau đó so sánh với mặc định 3072 MiB. Tùy chọn `--reference` dùng thuật toán chiếu và đóng gói voxel cũ. Nếu có `stress-bounded/` trong thư mục chạy, audit sẽ kiểm tra ma trận này. Giữ lại `stress/` để so sánh. Các lệnh chỉ chạy từng tác vụ CUDA trên một GPU.

## Mốc ban đầu ngày 16/12/2026

Xem [báo cáo chi tiết](EVAL_2026-12-16.md), [số liệu JSON](EVAL_2026-12-16.json) và [thiết kế Urban ADAS Lab](URBAN_ADAS_LAB.md).

| Bộ | Số ca đạt |
| --- | ---: |
| Model và CLI | 550 |
| Mô phỏng | 179 |
| nuScenes mini CPU | 880 |
| Backend | 202 |
| Kiểm tra đầu ra GPU | 120 |
| Urban Lab CPU và CUDA | 119 |

Tổng 2.050 ca pytest chính, không cộng 76 subtest. Đã chạy đủ 27 ca Playwright Next.js và 5 luồng Chromium riêng. Trang lab cục bộ được kiểm tra với 104 bản đồ. Báo cáo nêu rõ lỗi timeout đã sửa, mã thoát của lệnh điều phối, 2 frame thiếu radar và giới hạn hiệu chuẩn. File `exit-codes.tsv` ghi tên nhóm, mã thoát lệnh và mã thoát của tee.

Chạy trong WSL với môi trường đã cấu hình ở trên. Hai lệnh đầu chạy benchmark GPU và các job GPU từ giao diện. Lệnh thứ ba tạo báo cáo riêng cho lab, có thể truyền thêm đường dẫn video.

~~~bash
bash tools/run_test_suite.sh gpu
bash tools/run_test_suite.sh e2e-gpu
bash tools/run_urban_lab.sh
~~~

Đối chiếu kết quả CPU và CUDA đã lưu của lần đo này trên máy chạy bằng lệnh dưới đây. Đổi hai đường dẫn nếu tái lập trong thư mục khác.

~~~bash
RAV25_LAB_OUTPUT="$PWD/work/evaluation-zibSNw" RAV25_LAB_PREVIEW="$PWD/work/evaluation-zibSNw/preview2" "$RAV25_PYTHON" -m pytest -q evals/urban
~~~
