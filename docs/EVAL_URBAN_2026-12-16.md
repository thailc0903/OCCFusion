# Urban ADAS Lab · Đối chiếu ngày 16/12/2026

[Báo cáo gốc](EVAL_2026-12-16.md) · [Số liệu trước và sau](EVAL_URBAN_2026-12-16.json) · [Cách chạy](URBAN_ADAS_LAB.md) · [Bộ kiểm thử](TEST_AND_EVAL.md)

## 1. Kết luận cho kỹ sư

**Dùng nhánh nhẹ khi cần phát lại 10 Hz và xem nhanh diễn biến. Dùng OCCFusion tối ưu để chấm điểm và xem chi tiết.** Cả hai chỉ phục vụ phân tích, không gửi lệnh cho xe. Cảnh báo ưu tiên phải đi cùng tín hiệu gốc vì số âm giả tăng ở phép thử dịch ngang.

- GPU nhẹ dự báo đủ 81/81 frame trong hạn 100 ms khi nhận gói đã mã hóa từ RAM. P95 phản hồi 71,36 ms, tính cả giải mã, mặt nạ occupancy, flow radar và ba dự báo tương lai. Chất lượng phân lớp còn hạn chế, mIoU 8,36% trên 81 frame.
- FP32 đạt 23,07% mIoU trên 79 frame thích hợp. Trung vị forward nhanh hơn 13,72 lần so với bản gốc chạy lại. Đỉnh bộ nhớ cấp phát PyTorch giảm 53,63%. Vẫn có frame chậm.
- Số dương giả ưu tiên ở hành lang gốc giảm 33 → 5. Trên 312 hành lang dịch ngang, dương giả giảm 54 → 26 nhưng bỏ sót tăng 9 → 27. Không được diễn giải kết quả là giảm va chạm.
- Coverage trung bình vượt mục tiêu theo dõi 90% ở cả ba nhóm. Kích thước tập nhãn tăng, mức danh nghĩa 95% chưa đạt ở hai nhóm.
- Next.js có trang [Urban ADAS Lab](http://localhost:3000/urban-lab), lưu lịch sử duyệt theo SHA-256 trong SQLite. Bản thật không tự động được duyệt. Tài khoản QA chỉ thao tác trong thư mục kiểm thử.

## 2. Thiết bị, tập dữ liệu và cách so sánh

Đo tại máy bằng WSL, PyTorch 2.1, RTX 3050 Laptop 4 GiB, hai CPU logic trong WSL. Dùng nuScenes mini, 40 frame scene-0103 và 41 frame scene-0916. Clip kiểm thử là 32 ảnh CAM_FRONT của scene-0103, MJPEG 320 × 180, 2 Hz. Không nhận dữ liệu từ xe hoặc gọi VLM bên ngoài. Kết quả chỉ đại diện cho các bản ghi này.

Hai đối chứng được giữ riêng. “Lần trước” lấy từ JSON mốc đầu ngày. “Gốc chạy lại” là một lượt mới trên cùng thiết bị, checkpoint, dữ liệu và quy trình chấm điểm. GPU chạy tuần tự, một số tác vụ CPU và QA chạy đồng thời. Thời gian trên ổ Windows qua WSL phụ thuộc I/O, trạng thái bộ nhớ và tải nền. Không suy ra FPS camera trực tiếp từ thời gian của một kernel.

## 3. OCCFusion FP32 và CenterPoint

| FP32 | Gốc chạy lại | Tối ưu |
| --- | ---: | ---: |
| IoU | 44,17854% | 44,17922% |
| mIoU | 23,06768% | 23,06772% |
| Tiền xử lý · trung vị / p95 (s) | 2,68 / 4,75 | 0,59 / 0,79 |
| Forward · trung vị / p95 (s) | 45,99 / 59,82 | 3,35 / 12,82 |
| Toàn frame · trung vị / p95 (s) | 50,89 / 70,83 | 6,00 / 15,66 |
| Đỉnh cấp phát (MiB) | 5455,8 | 2529,7 |
| Toàn lượt (s) | 4017,09 | 686,58 |

Lần trước, trung vị forward FP32 là 41,79 giây. So với bản gốc chạy lại, trung vị toàn frame nhanh hơn 8,49 lần và tổng thời gian benchmark nhanh hơn 5,85 lần.

- Đối chiếu 79 cặp dự báo FP32 với cùng sample token và thông số mô hình. Cả hai lượt đều chạy mới 79 forward, không lấy dự báo cũ. Đối chiếu nhãn, SHA-256 và EvalMetric. Bỏ lần khởi động đầu khi tính độ trễ, giữ lần này trong điểm chất lượng. Tổng thời gian toàn lượt gồm khởi tạo, đọc và kiểm tra dữ liệu, dự báo, ghi file và chấm điểm.
- Bản tối ưu dùng gom điểm ổn định, giữ 35 điểm đầu mỗi voxel. Chia projection thành từng nhóm 8.192 voxel, khử cặp pixel–voxel trùng bằng khóa số nguyên, dựng ma trận CSR trực tiếp và tính lại khi lidar2img đổi. Đủ 237 lần dựng cho 79 frame × 3 tầng. Dữ liệu gốc và checkpoint giữ nguyên.
- Khi PyTorch giữ trên 3 GiB, giải phóng khối rỗi giữa các frame. Bước này nằm trong thời gian toàn frame. Thời gian forward tối đa vẫn có thể lớn, chẳng hạn frame 27 của scene-0103 mất 63,78 giây. Chưa có cơ sở đảm bảo độ trễ giới hạn trên.
- Hai frame số 0 thiếu radar đúng thời điểm. Scene-0103 thiếu hai kênh, scene-0916 thiếu cả năm kênh. OCCFusion gốc và tối ưu cùng đánh dấu `partial`, mã 2. Không dùng radar tương lai hoặc sao chép frame khác.

**Thử nghiệm ghép ngoại tuyến.** Cộng ma trận nhầm lẫn của 79 frame FP32 tối ưu và đúng hai frame khởi động của mô hình nhẹ, được IoU 43,8382% và mIoU 22,6004% trên 81 frame. Hai frame dự phòng có IoU 31,03% và mIoU 5,82%. Kết quả ghép không thay trạng thái của benchmark gốc. Chưa có cơ chế thay mô hình tự động trong worker của viewer.

### CenterPoint · 81/81 frame

| Chỉ số | Lần trước | Đo lại |
| --- | ---: | ---: |
| mAP | 41,2801% | 41,2801% |
| NDS | 47,7591% | 47,7591% |
| Predict trung vị / p95 (ms) | 64,79 / 90,17 | 64,02 / 79,94 |
| car AP | 87,49% | 87,49% |
| truck AP | 67,42% | 67,42% |
| bus AP | 97,69% | 97,69% |
| trailer AP | 0,00% | 0,00% |
| construction_vehicle AP | 0,00% | 0,00% |
| pedestrian AP | 87,26% | 87,26% |
| motorcycle AP | 49,04% | 49,04% |
| bicycle AP | 23,88% | 23,88% |
| traffic_cone AP | 0,02% | 0,02% |
| barrier AP | 0,00% | 0,00% |

## 4. Đối chiếu FP16 trên cùng sáu frame

| Chế độ | Forward đầu (ms) | Forward ấm (ms) | Toàn frame ấm (ms) | IoU | mIoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gốc · cache rig | 14848,1 | 2375,1 | 5317,9 | 48,1552% | 15,9322% |
| Tối ưu · cache rig | 3613,0 | 2045,1 | 3639,5 | 48,1570% | 15,9330% |
| Tối ưu · chiếu từng frame | 3078,0 | 2552,9 | 4153,7 | 48,1573% | 15,9671% |

Cùng sáu frame, FP32 có mIoU 15,9687%. Bản FP16 dùng cache tối ưu khác tối đa 6 voxel mỗi frame so với gốc FP16. Lần trước, trung vị forward ấm là 2430,1 ms.

Scene-0103, frame 3–8. Bỏ frame 3 khi tính trung vị sau khởi động. Đầu ra mạng được giảm còn nhãn và xác suất cao nhất ngay trên GPU ở bản tối ưu. Cách dùng lại ma trận theo rig chỉ là xấp xỉ cho thử nghiệm tốc độ. Với trôi hiệu chuẩn cần cập nhật theo ma trận từng frame. Điểm chất lượng tính trên cả sáu frame. Không so trực tiếp với mIoU của tập 79 frame.

## 5. Nhánh nhẹ theo thời gian

| Chế độ | IoU 81 frame | mIoU 81 frame | Trung vị / p95 xử lý (ms) | p95 phản hồi (ms) | Trễ hạn |
| --- | ---: | ---: | ---: | ---: | ---: |
| 24 epoch · từ đĩa | 33,94% | 7,83% | 165,59 / 196,78 | — | Không định thời |
| 24 epoch · RAM | 33,93% | 7,83% | 53,27 / 66,63 | 67,67 | 0/81 |
| 96 epoch · RAM + 4D | 34,46% | 8,36% | 66,17 / 70,57 | 71,36 | 0/81 |

| Nhánh 96 epoch | Trung vị / p95 (ms) |
| --- | ---: |
| Giải mã và dựng lưới | 18,66 / 20,69 |
| CUDA và truyền dữ liệu | 41,33 / 42,45 |
| Toàn bộ xử lý | 66,17 / 70,57 |
| Flow và ba dự báo | 5,89 / 7,85 |

Trên cùng 79 frame với OCCFusion, mạng nhẹ đạt IoU 34,54% và mIoU 8,41%. Đỉnh cấp phát 136,1 MiB. Huấn luyện 96 epoch mất 220,34 giây sau khi tạo bộ đặc trưng.

Mạng 225.872 tham số, 24 kênh đầu vào, đầu ra 200 × 200 × 16 voxel, 17 lớp. Chỉ học từ 323 frame mini_train. Giảm ảnh ngay khi giải mã JPEG, kết hợp độ cao LiDAR và vận tốc radar có bù chuyển động. Bản định thời gộp BatchNorm, dùng FP16 và bố trí channels-last. Báo cáo tách bản 24 epoch đọc đĩa, cùng trọng số khi phát lại từ RAM, và bản 96 epoch có thêm flow. Không quy toàn bộ thay đổi tốc độ cho GPU.

Đầu vào 10 Hz lấy từ 130.022.796 byte gói LiDAR, radar và ảnh JPEG đã nạp vào RAM. Với bản 96 epoch, mất 4,18 giây nạp dữ liệu và 1,01 giây khởi tạo. Thời gian phản hồi tính từ lịch nhận gói đến khi có kết quả, gồm trễ tích lũy, tính đủ frame đầu. Các phân vị thời gian xử lý đo sau frame đầu. Không tính ghi file, chấm GT, kết xuất Next.js hoặc kiểm chứng camera. Nguồn thật vẫn lấy mẫu 2 Hz, chưa đo trực tiếp camera 10 Hz.

| Nhánh · 26 cửa sổ | IoU | mIoU | EPE động (m/s) | ADE (m) | FDE (m) | FDE khi di chuyển (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid lần trước | 44,32% | 20,40% | 0,4531 | 0,5168 | 0,7755 | 2,6059 |
| kinematic | 43,66% | 20,24% | 0,4292 | 0,5165 | 0,7752 | 2,6304 |
| temporal | 44,32% | 20,40% | 0,4619 | 0,5286 | 0,7861 | 2,5916 |
| hybrid | 44,32% | 20,40% | 0,4531 | 0,5168 | 0,7755 | 2,6059 |
| GPU nhẹ + radar | 34,48% | 7,66% | 0,5353 | 0,5398 | 0,7988 | 3,0281 |

| Dự báo nhẹ | IoU | mIoU |
| --- | ---: | ---: |
| 0,5 s | 34,48% | 7,77% |
| 1,0 s | 34,48% | 7,63% |
| 1,5 s | 34,48% | 7,59% |

Nhánh nhẹ dùng vận tốc radar cục bộ không đổi, bảo toàn cấu trúc tĩnh. Trường flow thiếu bằng chứng được giữ ở vận tốc 0. Liên kết điểm gần nhau có thể lẫn đối tượng. Đánh giá cùng 26 anchor, cùng GT, hệ quy chiếu và mask của nhánh Temporal. Các đầu ra đã cố định trước khi đọc nhãn tương lai. Đây là chỉ số trên các cửa sổ chồng lấn, không phải 26 cảnh độc lập.

## 6. Dự báo và hiệu chuẩn của nhánh đầy đủ

| Thời gian trung vị / p95 (ms) | Lần trước | Đo lại |
| --- | ---: | ---: |
| Forward Temporal sau khởi động | 76,35 / 246,14 | 83,09 / 208,12 |
| Mạng trong Lab | 220,84 / 349,19 | 217,40 / 329,38 |
| Trộn vận tốc | 15,44 / 20,83 | 15,18 / 18,00 |
| Dự báo từ cache, gồm hai bước trên | 1385,22 / 1505,37 | 1356,24 / 1572,48 |
| Kiểm chứng và đọc dữ liệu | 264,23 / 363,77 | 274,23 / 304,07 |

Phép đo Temporal tách riêng chỉ tính forward từ cửa sổ thứ hai. Các dòng Lab gồm cả cửa sổ đầu và chạy với cache dữ liệu đã xác minh.

Mạng Temporal và gate giữ nguyên điểm chất lượng ở độ chính xác báo cáo. EPE động của prior động học vẫn tốt hơn Hybrid. Gate có trọng số 0,25 / 1 / 0 theo dải tốc độ, được fit trên 12 cửa sổ. Cache box hiện có cho validation, nguồn prior của tập fit và validation chưa đồng nhất. Không thay checkpoint nền.

| Coverage | Lần trước | Đo lại |
| --- | ---: | ---: |
| Chung | 89,255% | 94,283% |
| Động | 88,782% | 95,739% |
| Vùng chiếm dụng | 84,154% | 90,205% |

Trên 2.079.395 mẫu, ECE trước và sau chia nhiệt độ là 0,049229 và 0,020111, Brier 0,053412 và 0,045691, NLL 0,254711 và 0,160905. ECE sau hiệu chuẩn không thay đổi so với lần chạy trước.

Cùng 6 cửa sổ fit nhiệt độ và 6 cửa sổ khác để fit ngưỡng, tách cảnh khỏi validation. Giữ T = 1,5. Mức tin cậy danh nghĩa tăng 90% → 95%, không đổi ngưỡng theo nhãn validation. Tập nhãn trung bình tăng 3,70 → 5,69 lớp. Ước lượng phân phối từ top-1 bằng cách chia đều phần xác suất còn lại là một xấp xỉ. Các voxel và cửa sổ tương quan, cần thêm cảnh độc lập trước khi ngoại suy.

## 7. Cảnh báo giả và nguy cơ bỏ sót

Định nghĩa sự kiện là có ít nhất một voxel vật cản có GT trong footprint xoay khi ego giữ nguyên vận tốc. Có 29.310 voxel được chấm tại 78 mốc gốc. Tín hiệu gốc được giữ nguyên. Mức ưu tiên giữ đối tượng dễ tổn thương, cọc tiêu, bằng chứng LiDAR, bề mặt thẳng đứng hoặc đủ ô lân cận. Chọn ngưỡng 8 bằng 180 mẫu trên mini_train, cho phép mất tối đa 2% dương thật đã phát hiện trên tập fit. Điều kiện này không đảm bảo trên tập ngoài mẫu.

| Tập và mức cảnh báo | TP | FP | FN | TN | Precision | Recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gốc · mọi giao | 0 | 33 | 0 | 45 | 0% | Chưa đo được |
| Gốc · ưu tiên | 0 | 5 | 0 | 73 | 0% | Chưa đo được |
| Dịch ngang · mọi giao | 197 | 54 | 9 | 52 | 78,49% | 95,63% |
| Dịch ngang · ưu tiên | 179 | 26 | 27 | 80 | 87,32% | 86,89% |

- Tại 0,5 / 1 / 1,5 giây, số dương giả gốc lần lượt là 11 / 10 / 12, sau phân mức là 2 / 1 / 2. Tỷ lệ FP trên mẫu âm giảm từ 42,31% xuống 6,41%.
- Hành lang dịch ngang ±3,5 và ±7 m dùng GT thật với vị trí ego giả định. Không gộp với hành lang gốc. Thử nghiệm đầu chỉ giữ vật cản có bằng chứng rõ, có 16 FP và 33 FN ở hành lang dịch ngang. Bổ sung điểm lân cận khôi phục 6 TP, đánh đổi thêm 10 FP. Đây là phân tích thăm dò trên cùng tập, cần xác nhận độc lập.
- Năm ca ưu tiên xem lại là scene-0916, các frame 16, 15, 29, 18 và 11. Không dùng VLM để thay đổi nhãn, cấp duyệt hay gửi dữ liệu.

## 8. Ma trận cảm biến và thời tiết

| Nhánh | Kịch bản | mIoU cũ % | mIoU mới % | IoU mới % | Cũ (ms) | CSR (ms) | CSR + giới hạn cache (ms) | Đỉnh MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CR | clean | 18,37 | 18,37 | 35,09 | 56990,4 | 3053,8 | 3101,5 | 2313,3 |
| CR | rain_s2 | 15,17 | 15,17 | 31,32 | 52489,3 | 3574,1 | 3130,9 | 2313,6 |
| CR | rain_s3 | 5,61 | 5,61 | 24,30 | 46083,6 | 3043,2 | 3057,1 | 2311,5 |
| CR | fog_s2 | 17,82 | 17,82 | 34,57 | 47347,6 | 3062,0 | 3057,4 | 2311,4 |
| CR | cam_front_drop | 16,50 | 16,50 | 30,56 | 47380,9 | 3011,4 | 3489,3 | 2313,3 |
| CR | extrinsic_drift_2deg | 17,03 | 17,03 | 34,64 | 53790,4 | 3029,5 | 3100,3 | 2313,0 |
| CL | clean | 21,96 | 21,96 | 44,84 | 43226,9 | 3186,2 | 3176,6 | 2439,6 |
| CL | rain_s2 | 15,83 | 15,83 | 36,14 | 43360,0 | 8479,3 | 5205,6 | 2438,9 |
| CL | rain_s3 | 6,95 | 6,95 | 32,11 | 40925,9 | 30535,4 | 3259,0 | 2438,7 |
| CL | fog_s2 | 18,69 | 18,69 | 37,02 | 42271,3 | 43312,8 | 3295,7 | 2439,4 |
| CL | cam_front_drop | 20,19 | 20,19 | 43,37 | 43647,5 | 32639,1 | 3938,5 | 2439,3 |
| CL | extrinsic_drift_2deg | 20,79 | 20,79 | 44,70 | 47279,8 | 44057,1 | 3291,8 | 2441,1 |
| CLR | clean | 22,78 | 22,79 | 45,69 | 77880,5 | 3199,1 | 3204,1 | 2526,1 |
| CLR | rain_s2 | 17,58 | 17,58 | 37,55 | 67529,0 | 3298,5 | 3358,7 | 2525,2 |
| CLR | rain_s3 | 9,10 | 9,10 | 32,82 | 86374,0 | 4042,0 | 7431,1 | 2525,2 |
| CLR | fog_s2 | 19,21 | 19,22 | 38,34 | 70558,0 | 3410,0 | 7347,8 | 2525,4 |
| CLR | cam_front_drop | 20,74 | 20,74 | 44,52 | 68655,2 | 3214,0 | 3325,4 | 2526,3 |
| CLR | extrinsic_drift_2deg | 21,45 | 21,45 | 45,65 | 72803,4 | 4187,2 | 3291,5 | 2525,0 |
| Ghép | clean | 23,90 | 23,90 | 45,77 | 220,8 | 257,8 | 210,4 | — |
| Ghép | rain_s2 | 18,25 | 18,24 | 38,75 | 225,9 | 242,9 | 209,2 | — |
| Ghép | rain_s3 | 7,61 | 7,61 | 30,45 | 252,9 | 225,3 | 198,2 | — |
| Ghép | fog_s2 | 21,30 | 21,30 | 40,70 | 252,4 | 204,5 | 202,9 | — |
| Ghép | cam_front_drop | 21,93 | 21,93 | 43,93 | 206,3 | 205,7 | 202,5 | — |
| Ghép | extrinsic_drift_2deg | 22,39 | 22,40 | 45,29 | 203,2 | 219,9 | 206,1 | — |

Giải phóng bộ nhớ đệm khi giữ trên 3 GiB cải thiện CL ở kịch bản lệch ngoại chuẩn, từ 44,06 s xuống 3,29 s. CLR khi mưa nặng lại chậm hơn, từ 4,04 s lên 7,43 s. Đo trên bốn frame mỗi hàng, không thể quy mọi dao động cho thay đổi cache. Việc giải phóng diễn ra ngoài thời gian forward. Có 68 lần giải phóng, tổng 1516,88 ms. Ghép đạt mIoU cao nhất trên dữ liệu sạch, CLR dẫn đầu khi mưa nặng.

Cùng seed 42, bốn frame cho mỗi cấu hình và điều kiện. Mỗi lượt 72 forward thực, 24 hàng gồm cả ghép kết quả. Chạy hai lượt mới để tách ảnh hưởng của việc giải phóng bộ nhớ. CR là camera và radar, CL là camera và LiDAR, CLR có cả ba. Chỉ số thời gian là trung vị forward kèm hậu xử lý CPU, tính riêng chi phí ghép CPU cho ensemble. Độ trễ chạy ba mạng phải được tính thêm khi lựa chọn ensemble. Các kịch bản hỏng cảm biến và thời tiết là mô phỏng. Không suy diễn về thời tiết thật.

## 9. Video, LiDAR và giao diện

LiDAR BEV trên 81 frame có trung vị / p95 gồm đọc file 9,21 / 11,58 ms, lần trước 9,57 / 11,78 ms. IoU nhị phân BEV 16,97%, tỷ lệ có bằng chứng trực tiếp 11,76%.

Video online đo 10,59 / 13,63 ms so với 16,23 / 23,78 ms lần trước. Phát lại 10 Hz không trễ hạn trên 32 frame, p95 phản hồi 15,75 ms. Offline xử lý 1,48 giây so với 1,80 giây, có 23/31 cặp ghép theo chiều thuận qua kiểm tra. Chênh lệch thời gian của các nhánh không đổi thuật toán có thể do tải nền.

Bản đồ video đơn mắt không có hiệu chuẩn độ sâu theo mét. Các màn hình xem video và dữ liệu nuScenes có trục thời gian độc lập. Trên trang Next.js, chọn anchor và bốn nút thời gian để xem occupancy cùng vector chuyển động. Hai bản đồ còn lại luôn là bằng chứng tại anchor. Phiên bản báo cáo đã duyệt không chuyển trạng thái sang phiên bản khác. Không có API xuất bản phân tích này sang hệ thống điều khiển.

## 10. Kiểm thử và bằng chứng

| Bộ kiểm tra | Đạt | JUnit (s) | Bằng chứng trong work/ |
| --- | ---: | ---: | ---: |
| unit | 618 | 83,28 | test-suite-VxsMex/unit.xml |
| synthetic | 179 | 5,02 | test-suite-VxsMex/synthetic.xml |
| mini | 880 | 324,45 | test-suite-Ixb1I6/mini.xml |
| web | 209 | 1375,47 | test-suite-VuPxwo/web.xml |
| lab-eval | 119 | 3,97 | after-R9XmRA/lab-eval.xml |
| stream-eval | 91 | 8,55 | after-R9XmRA/stream-eval.xml |
| gpu-audit | 120 | 11,05 | test-suite-vodizw/gpu-audit.xml |
| projection | 83 | 6,36 | after-R9XmRA/projection.xml |

| Nhóm Next.js | Playwright | Luồng Chromium riêng | Thư mục QA |
| --- | ---: | ---: | ---: |
| review | 18 | 0 | review-qa-uo42f8pl |
| jobs | 4 | 0 | jobs-qa-6yc6okf_ |
| benchmark | 4 | 0 | benchmark-qa-kc2xoi_3 |
| csrf | 0 | 1 | csrf-qa-n_sgmqgw |
| detection | 0 | 1 | detection-qa-i35gplhc |
| cameras | 0 | 1 | cameras-qa-mdb85f1t |
| detection-benchmark | 0 | 1 | detection-benchmark-qa-wym3samw |
| urban | 1 | 0 | urban-qa-gr4ca4wm |
| smoke | 1 | 0 | job-smoke-3oor0u32 |
| detection-smoke | 0 | 1 | detection-smoke-qa-sz88xla5 |

Tổng 2299 ca pytest chính, 28 ca Playwright và 5 luồng Chromium độc lập đều đạt. Không cộng lặp 76 subtest, các lượt chạy lại, kiểm tra bổ sung cùng mã test hoặc 104 thao tác bản đồ. Bản HTML tĩnh đã qua kiểm tra riêng. Hai job GPU thật chạy mỗi loại đúng một lần. Job detection một frame vẫn chờ đánh giá theo bộ dữ liệu, kết quả mAP lấy từ benchmark đủ 81 frame.

Bộ Jobs từng vượt qua bốn test trình duyệt nhưng không qua đối chiếu sau khởi động. Đã sửa trường heartbeat động ở job kết thúc, bổ sung phép thử lùi heartbeat và xác minh lại toàn bộ nhóm. Bộ chọn hiển thị vận tốc ban đầu trùng tên SVG, đã sửa theo vai trò checkbox. Đối chiếu preprocessor phát hiện radar float64 chưa được chuyển về float32, đã sửa và kiểm tra lại trên frame 3 scene-0103 với sai khác lớn nhất bằng 0 ở ảnh, tọa độ và đặc trưng LiDAR/radar. Còn cảnh báo của thư viện về API cũ và sparse CSR thử nghiệm.

### Dữ liệu tại máy

- Thư mục chính là `work/after-R9XmRA/`. Các nhánh `occupancy/`, `fast-fp32/`, `detection/`, `online*/`, `stream*/`, `stress/`, `stress-bounded/` giữ các lượt đo riêng. Mã thoát từng bước trong `exit-codes.tsv` và `fast-fp32.exit`.
- `urban/` lưu thí nghiệm ưu tiên ban đầu. `lab2/urban/`, `lab2/urban-gpu/`, `lab2/urban-mining/` và [review.html](../work/after-R9XmRA/lab2/review.html) là thí nghiệm cuối.
- Next.js đọc bản cục bộ `work/urban_lab/current`. Xem [ảnh desktop](../work/urban-qa-gr4ca4wm/urban-desktop.png) và [ảnh mobile](../work/urban-qa-gr4ca4wm/urban-mobile.png). Kết quả E2E tổng hợp từ `next-e2e-e72ptan7`, `next-e2e-nvbdsw4r`, `next-e2e-93fl6xjk` theo thứ tự, dùng lượt Jobs đã sửa.
- Bản chuẩn đầu ngày và phép so sánh JSON nằm trong `docs/`. Dữ liệu, trọng số và thư mục `work/` chỉ có trên máy chạy.

### Tái tạo bảng số liệu từ bằng chứng đã lưu

~~~bash
out=work/after-R9XmRA
py="$HOME/.venvs/rav25/bin/python"
"$py" -m tools.urban_lab.compare --run "$out" --lab "$out/lab2" --junit work/test-suite-VxsMex/unit.xml work/test-suite-VxsMex/synthetic.xml work/test-suite-Ixb1I6/mini.xml work/test-suite-VuPxwo/web.xml "$out/lab-eval.xml" "$out/stream-eval.xml" work/test-suite-vodizw/gpu-audit.xml "$out/projection.xml" --browser work/next-e2e-e72ptan7/summary.json work/next-e2e-nvbdsw4r/summary.json work/next-e2e-93fl6xjk/summary.json --output docs/EVAL_URBAN_2026-12-16.json
~~~
