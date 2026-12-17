# Đánh giá Student v3 trên nuScenes · 17/12/2026

[Kết quả 16 lớp, precision, recall, FP, FN và log từng lượt](../work/lab-next8/eval-r0iGxy/comparison.md) · [Đối chứng v2](../work/lab-next7/eval-NfSpRm/comparison.md)

Giữ Student v1 làm mốc. Chưa có phiên bản đạt đồng thời yêu cầu semantic, cảnh báo, flow và hiển thị. Chỉ dùng phân tích offline và kỹ sư review.

## Phạm vi

Hai đợt có cùng 184 token thuộc 23 cảnh trong 1.203 frame đã chọn theo stride 5 và cùng checkpoint, ma trận nhầm lẫn v1. Mini trùng 81 token và 26 cửa sổ, kết quả dự báo v1 giống nhau. Số đo Next.js của v2 và v3 thuộc hai lần chạy khác nhau. 184 frame đã được dùng phân tích lỗi nhiều lần nên cần kiểm chứng trên cảnh độc lập.

## Nhận diện

V3 tăng IoU ở 13/16 lớp so với v2, 8/16 so với v1. Mức tăng không bù được phần giảm của motorcycle và pedestrian. Precision người đi bộ tăng từ 16,77% ở v1 lên 29,62% nhưng recall giảm từ 21,53% xuống 12,17%. FP người đi bộ giảm từ 47.818 xuống 12.943, còn cao hơn Rare 515 voxel. Ở lớp xe máy, v3 chỉ có 1 TP trong 1.007 voxel thật trải trên 6 cảnh. Xe đạp có 70 TP trong 4.855 voxel, tập trung ở 2/16 cảnh có nhãn. Đây là số voxel, không phải số đối tượng.

## Dự báo và cảnh báo trên mini

| Mô hình | EPE m/s | ADE m | FDE m | FP/FN thô dịch ngang | FP/FN ưu tiên dịch ngang | FN ưu tiên mới so với v1 |
|---|---:|---:|---:|---:|---:|---:|
| v1 | 0,53277 | 0,50311 | 0,74423 | 17/28 | 17/28 | 0 |
| v2 | 0,52867 | 0,49826 | 0,74547 | 18/26 | 15/28 | 2 |
| v2 weighted | 0,52841 | 0,49863 | 0,74245 | 18/25 | 15/27 | 2 |
| v3 | 0,53309 | 0,50339 | 0,74449 | 16/29 | 16/29 | 1 |
| v3 weighted | 0,53257 | 0,50019 | 0,74337 | 16/28 | 16/28 | 1 |

Hành lang gốc có 6 FP, 72 TN và không có sự kiện dương. Không thể đánh giá recall trên nhóm này. Trong 312 tình huống dịch ngang có 206 dương. V3 weighted sửa một FN và phát sinh một FN tại token `6832e717621341568c759151b5974512`, +7 m, 0,5 s. Lỗi có ngay ở dự đoán thô. Chỉ thay đổi tầng ưu tiên không thể khôi phục trường hợp này.

## Next.js với tải nền khoảng một lõi CPU

| Mô hình | Hz | p95 ms | Max ms | ≥100 ms | Gián đoạn chuỗi | Đạt |
|---|---:|---:|---:|---:|---:|---|
| v1 đợt v2 | 9,989 | 83,29 | 115,19 | 2 | 0 | Không |
| v2 | 9,957 | 95,10 | 112,80 | 1 | 1 | Không |
| v2 weighted | 9,995 | 90,39 | 91,09 | 0 | 0 | Có |
| v1 đợt v3 | 9,989 | 79,85 | 111,65 | 1 | 0 | Không |
| v3 | 9,990 | 77,91 | 78,21 | 0 | 0 | Có |
| v3 weighted | 9,989 | 83,89 | 116,69 | 1 | 0 | Không |

Mỗi lượt đo 301 frame replay preload. Cận trên độ trễ v3 weighted vượt ngân sách tại sequence 199. Các chu kỳ worker hoàn chỉnh không báo trễ. Chưa đủ dữ liệu để quy lỗi cho radar hoặc trình duyệt. V3 có khoảng cách hiển thị tối đa 133,4 ms dù latency đạt, nên không thể coi nhịp từng frame là cố định.

## Thử nghiệm v4

Dùng checkpoint v1 cố định để phạt khi hạ điểm mẫu đúng và kiểm soát thay đổi ở biên phân loại. V3 áp dụng phạt mẫu âm ngay khi lớp vắng mặt trong crop, có thể làm giảm recall. V4 chỉ dùng phạt phân loại khi có mẫu dương cùng lớp và vẫn ràng buộc độ lệch so với v1. Radar thử giữ đồng thuận khi nhiều phản hồi chuyển động nhất quán. Mỗi chu kỳ worker ghi thêm frame chậm nhất. Hai lượt kiểm tra CPU trên cùng 81 ảnh cho median mã hóa PNG 1,84 → 0,84 ms, độ dài base64 trung bình 6.294 → 4.018 byte, SHA-256 của chuỗi pixel BGR giải mã trùng nhau. Cần đo lại E2E.

Chạy `bash tools/run_student_v4.sh bench`, sau đó `bash tools/run_student_v4.sh loaded` và `bash tools/run_student_v4.sh report`. Kết quả riêng trong `work/lab-next9`.
