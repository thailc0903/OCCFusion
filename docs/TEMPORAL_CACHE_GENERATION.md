# Tạo cache mini_train cho temporal occupancy

Mốc này bổ sung đường tạo cache từ checkpoint OCCFusion C+L+R đã kiểm chứng.
Đầu vào temporal dự kiến là ba occupancy prediction lịch sử, confidence
max-softmax và valid mask riêng sau căn chỉnh SE(3). Giữ backbone cố định;
bước sau mới triển khai và huấn luyện temporal head nhỏ. Không cần logits
hoặc feature cache cho hướng thử nghiệm đầu tiên này. Max-softmax chưa được
hiệu chuẩn và không phải phân phối đầy đủ của 17 lớp.

Không có model temporal được huấn luyện trong mốc tạo cache. Future GT và
future ego pose chỉ thuộc nhánh target/evaluation offline. Không có flow
supervision, EPE hoặc ADE/FDE mới.

## Công cụ và phạm vi

- `tools/generate_temporal_cache.py`: planner dùng Python standard library;
  execution tái sử dụng nguyên `BaselineSession`, config và preprocessing của
  benchmark đã kiểm chứng. Không sửa checkpoint, model hoặc giao thức v1.
- `--selection pilot`: history của potential window đầu tiên theo scene và
  thời gian, không chọn theo metric. Snapshot hiện có chọn scene-0061 frame
  **14/15/16**, anchor `88449a5cb1644a199c1c11f6ac034867`.
- `--selection minimum`: hợp duy nhất **186 frame** phục vụ **147 potential
  train windows**. Đây là dự kiến từ audit, chưa phải số window đã sẵn sàng.
- `--plan-only`: kiểm tra liên kết plan/manifest/inventory/split/cutoff và ghi
  selection cùng hash snapshot; không import NumPy, SDK hoặc model.
- `--execute`: cần Linux/WSL và fingerprint môi trường/config/checkpoint đúng
  baseline gốc. Một model load mỗi tiến trình, FP32, batch 1, CUDA 0.
- `--verify-only --resume`: xác minh lại cache hiện có, không load model hoặc
  forward. Có đọc/hash checkpoint trong bước xác minh baseline môi trường.

Execution không duyệt/đọc GT, không gọi evaluator metric, không đọc/ghi queue
hoặc database, không khởi động worker. Cache nằm dưới `work/forecasting` để
không tự xuất hiện thành prediction run trong viewer. Không nhận cache
legacy làm đầu vào lịch sử đã được chứng nhận.

## Tính toàn vẹn và resume

Runtime phải khớp **shared fingerprint gốc**. Nếu khác phiên bản thư viện,
config, weights, đường dẫn canonical hoặc mã preprocessing, chương trình
dừng; không đổi fingerprint cũ để làm cho cache có vẻ tương thích.

Mỗi frame kiểm tra SDK split/token/timestamp/LiDAR filename, hash sensor thật
trước và sau forward, schema prediction và sensor provenance. Exporter
benchmark hiện ghi split mini_val; wrapper sửa **hai khai báo split** trong
metadata/report thành mini_train trước khi hash và commit. Không thay tensor
hoặc raw-input fingerprint. Exporter được truyền bản sao metadata để trường
point_counts thêm sau preprocessing không làm thay đổi fingerprint input.

Attempt mới ở thư mục UUID `.pending`; chỉ publish sau kiểm tra. Không tái
sử dụng attempt dang dở. Resume xác minh lại selection, snapshot, raw sensor,
receipt và artifact hash trước khi reuse prediction. Cache đã publish bị
sửa/hỏng làm chương trình dừng; không ghi đè hoặc âm thầm thay thế. Lỗi GPU
hoặc khởi tạo model dừng ngay, không tự retry. Bản ghi mỗi invocation được
giữ ở `sessions/`; `progress.json` là trạng thái invocation gần nhất.

Execution giữ OS flock cùng GPU lane của worker qua `VIEWER_GPU_LOCK`
(mặc định `work/inference-worker/gpu.lock`). Worker đang giữ lane thì công cụ
dừng ngay. Không bật worker trong khi chạy mốc này. Hai thư mục output khác
nhau vẫn dùng chung lane GPU.

`cache_complete` nghĩa là cache đã được kiểm tra, **không** đồng nghĩa tensor
dataset đã sẵn sàng huấn luyện. `verified_history_window_ids` chỉ xác nhận
ba history cache và cutoff; phải chạy audit GT/manifest mới ở bước dưới.

## Chạy trên WSL bằng một lệnh

Từ đúng canonical path của deployment cũ:

```bash
cd '/mnt/d/New folder/OCCFusion'
bash tools/run_temporal_cache_milestone.sh
```

Launcher chạy kiểm thử CPU → pilot → tập tối thiểu → audit CPU mới; lỗi ở
bất kỳ bước nào thì dừng. Python mặc định là
`/home/hatis/.venvs/rav25/bin/python`; có thể đặt `TEMPORAL_MODEL_PYTHON`,
nhưng môi trường khác baseline vẫn bị từ chối. Đây là lệnh tạo output mới.

Pilot và minimum dùng thư mục riêng để bằng chứng pilot độc lập. Minimum
tạo lại ba frame pilot, không copy hoặc đổi receipt pilot. Cần dự trù thêm
ba forward; chưa có số đo thời gian GPU mới. Ước tính payload tối thiểu cũ
khoảng 307–334 MiB, chưa gồm staging, lỗi và reserve.

## Chạy từng bước và tiếp tục sau gián đoạn

```bash
cd '/mnt/d/New folder/OCCFusion'

# Bước 1: pilot mới, ba frame thật.
/home/hatis/.venvs/rav25/bin/python -B tools/generate_temporal_cache.py \
  --execute --selection pilot --out-dir work/forecasting/train_cache_pilot_v1

# Bước 2: sau khi pilot thành công, tạo tập tối thiểu.
/home/hatis/.venvs/rav25/bin/python -B tools/generate_temporal_cache.py \
  --execute --selection minimum --out-dir work/forecasting/train_cache_minimum_v1

# Chỉ khi output minimum đã tồn tại/gián đoạn: dùng thay lệnh bước 2.
/home/hatis/.venvs/rav25/bin/python -B tools/generate_temporal_cache.py \
  --execute --selection minimum --resume \
  --out-dir work/forecasting/train_cache_minimum_v1

# Chỉ xác minh cache, không forward; exit 2 nếu còn thiếu cache.
/home/hatis/.venvs/rav25/bin/python -B tools/generate_temporal_cache.py \
  --verify-only --selection minimum --resume \
  --out-dir work/forecasting/train_cache_minimum_v1

# Bước 3: audit mới, giữ nguyên audit cũ và validation window IDs.
CUDA_VISIBLE_DEVICES='' /home/hatis/.venvs/rav25/bin/python -B tools/prepare_temporal_training.py \
  --extra-cache-root work/forecasting/train_cache_minimum_v1 \
  --out-dir work/forecasting/training_readiness_after_cache_v1
```

Nếu pilot gián đoạn, thêm `--resume` vào đúng lệnh pilot. Nếu audit gián
đoạn, làm theo điều kiện `--resume-audit` hiện có; không ghi đè audit cũ.
`--extra-cache-root` có thể lặp lại; cache trùng đường dẫn chỉ audit một lần,
ẩn/staging không được nhận. Dữ liệu mới không tự mở rộng approval cũ.

Planner có thể chạy bằng Python Windows mà không cài dependency. Selection
lưu đường dẫn snapshot theo host để kiểm tra resume; bản plan tạo trên
Windows dành cho xem xét. Khi chạy GPU trên WSL, tạo output execution mới
theo các lệnh trên, không sửa path/fingerprint trong bản plan Windows.

## Điều kiện nghiệm thu

1. Kiểm thử CPU đạt, pilot có ba prediction thật được publish và xác minh.
2. Minimum có đủ 186 cache hợp lệ; không sử dụng mini_val làm train.
3. Audit mới xác nhận số window train thực tế; kỳ vọng 147 nếu input không
   đổi và mọi forward đều thành công. Validation vẫn đúng 26 window cũ.
4. Giữ nguyên benchmark/evaluation/approval/queue cũ; chưa tuyên bố đã có
   temporal training hoặc chứng minh held-out độc lập của checkpoint.

## Kiểm chứng của lần triển khai 03/12/2026

Phiên Windows hiện tại không truy cập được WSL (`Wsl/E_ACCESSDENIED`). Python
Windows thiếu NumPy; thử cài NumPy vào cache QA không tìm được distribution
qua nguồn package hiện có. Do đó chưa chạy lại hai bộ CPU cũ cần NumPy,
chưa thực hiện pilot GPU hoặc tạo prediction train mới.

**29 kiểm thử mới đạt** trong 2,439 giây. Bộ
`test_temporal_cache_generation.py` chạy bằng standard library, kiểm tra
selection trên snapshot thật và orchestration bằng fixture tách biệt. Fixture
không phải prediction thực. Các plan chỉ chứng minh tập công việc được chọn,
không chứng minh GPU inference thành công. Mốc chỉ hoàn tất phần mã/QA CPU
cho đến khi có đủ các bằng chứng runtime ở trên. Log:
`work/forecasting/cache_generation_qa_v1/tests.log`.

Đã chạy planner trên snapshot thật: pilot 3 frame/1 potential window;
minimum 186 frame/147 potential windows. Selection được lưu riêng ở
`work/forecasting/cache_generation_plan_review_20261203/{pilot,minimum}`.
Đã kiểm tra cú pháp năm file Python thay đổi/thêm và `git diff --check`.
Chưa kiểm tra được launcher bằng Bash: Git Bash trên host cũng bị từ chối
khởi tạo MSYS (`0xC0000022`). Không coi launcher là đã chạy thành công.
