# Đánh giá Trainval Part 1 · Baseline, VRU và Rare

Rare tăng mIoU từ 12,0004% lên 13,5650% trên cùng 184 frame, tăng ở 22/23 cảnh và 15/16 lớp. Giữ VRU làm đối chứng. Chưa thay cấu hình mặc định vì Rare bỏ sót thêm 5.635 voxel người đi bộ và chưa có phép đo Next.js riêng.

## Độ phủ và kiểm tra dữ liệu

Tập validation gồm 23 cảnh ngoài mini, lấy một trong năm frame, đủ 184/1.203 token của index. Đã đối chiếu thứ tự token, SHA-256 checkpoint, từng ô ma trận nhầm lẫn cộng từ 23 cảnh và kết quả VRU ở lượt trước. Lượt này đã dùng Part 1 để phân tích lỗi và chọn phương pháp. Cần xác nhận trên cảnh khác trước khi kết luận về khả năng khái quát.

Rare tinh chỉnh 24 epoch từ VRU, kết hợp 323 frame mini_train và 240 frame train của 61 cảnh bổ sung. Không có token hoặc cảnh bổ sung trùng với tập chấm. Trong 240 frame có 111 frame chứa xe đạp, 104 chứa xe máy và 214 chứa người đi bộ. Một frame có thể thuộc nhiều nhóm. Thay đổi dữ liệu, lấy mẫu và hàm mất mát đồng thời nên chưa tách được đóng góp riêng.

| Chỉ số % | Baseline | VRU | Rare | Δ Rare − VRU (điểm %) |
| --- | --- | --- | --- | --- |
| occupancy_iou | 35.4029 | 36.5904 | 36.7759 | +0.1855 |
| semantic_miou | 11.3687 | 12.0004 | 13.5650 | +1.5646 |

## IoU 16 lớp trên Part 1

FP là số voxel dự đoán thừa, FN là số voxel bỏ sót. Mũi tên chỉ VRU → Rare. mIoU là trung bình trên 16 lớp sau khi cộng ma trận nhầm lẫn.

| Lớp | GT | Baseline % | VRU % | Rare % | Δ điểm % | FP | FN |
| --- | --- | --- | --- | --- | --- | --- | --- |
| barrier | 61522 | 5.2966 | 5.4860 | 6.5663 | +1.0803 | 26502 → 35564 | 56693 → 55147 |
| bicycle | 4855 | 0.3202 | 1.2100 | 1.3185 | +0.1086 | 765 → 909 | 4787 → 4779 |
| bus | 26800 | 10.7497 | 9.8468 | 13.9096 | +4.0628 | 62305 → 23906 | 18026 → 19747 |
| car | 197085 | 16.0026 | 17.5941 | 20.8250 | +3.2309 | 305272 → 190210 | 108700 → 116431 |
| construction_vehicle | 30830 | 11.2306 | 10.7453 | 12.9007 | +2.1554 | 13571 → 26694 | 26059 → 23409 |
| motorcycle | 1007 | 0.0000 | 0.5682 | 0.5590 | -0.0092 | 577 → 603 | 998 → 998 |
| pedestrian | 44767 | 7.5949 | 7.7077 | 9.2945 | +1.5868 | 97312 → 12428 | 33816 → 39451 |
| traffic_cone | 17177 | 4.5283 | 4.0233 | 5.1660 | +1.1427 | 1390 → 1774 | 16430 → 16198 |
| trailer | 3980 | 0.0000 | 0.0000 | 2.8173 | +2.8173 | 533 → 3403 | 3980 → 3772 |
| truck | 84268 | 13.7296 | 14.6474 | 15.5790 | +0.9316 | 33780 → 40239 | 66977 → 64871 |
| driveable_surface | 1856638 | 26.1019 | 28.5029 | 30.2973 | +1.7944 | 1372009 → 959495 | 936380 → 1003426 |
| other_flat | 93557 | 5.7097 | 8.2718 | 8.5001 | +0.2282 | 46545 → 22854 | 81968 → 83662 |
| sidewalk | 523336 | 10.8102 | 10.8705 | 11.9541 | +1.0836 | 493515 → 369296 | 412799 → 416630 |
| terrain | 1072747 | 15.8756 | 16.0793 | 18.9343 | +2.8551 | 546625 → 919688 | 812364 → 695493 |
| manmade | 1835301 | 23.3509 | 24.3289 | 25.4635 | +1.1346 | 804062 → 762452 | 1193173 → 1173822 |
| vegetation | 1587981 | 30.5985 | 32.1241 | 32.9545 | +0.8305 | 731106 → 759918 | 842996 → 814242 |

## Xe hai bánh và người đi bộ

| Lớp | Mô hình | TP | Precision % | Recall % | Cảnh có TP | Cảnh có GT |
| --- | --- | --- | --- | --- | --- | --- |
| bicycle | VRU | 68 | 8.1633 | 1.4006 | 2 | 16 |
| bicycle | Rare | 76 | 7.7157 | 1.5654 | 2 | 16 |
| motorcycle | VRU | 9 | 1.5358 | 0.8937 | 2 | 6 |
| motorcycle | Rare | 9 | 1.4706 | 0.8937 | 2 | 6 |
| pedestrian | VRU | 10951 | 10.1152 | 24.4622 | 19 | 20 |
| pedestrian | Rare | 5316 | 29.9594 | 11.8748 | 18 | 20 |

### bicycle

| Mô hình | GT lớp này bị dự đoán thành | Nguồn FP |
| --- | --- | --- |
| VRU | free 1442, manmade 743, pedestrian 551, sidewalk 447 | free 227, manmade 150, vegetation 135, car 79 |
| Rare | free 1647, manmade 798, terrain 549, driveable_surface 411 | free 263, manmade 148, car 128, vegetation 127 |

### motorcycle

| Mô hình | GT lớp này bị dự đoán thành | Nguồn FP |
| --- | --- | --- |
| VRU | free 318, car 240, sidewalk 110, pedestrian 101 | free 154, manmade 110, vegetation 98, car 67 |
| Rare | free 365, car 217, manmade 139, vegetation 95 | free 177, manmade 114, car 82, pedestrian 70 |

### pedestrian

| Mô hình | GT lớp này bị dự đoán thành | Nguồn FP |
| --- | --- | --- |
| VRU | free 18368, manmade 6918, car 2218, vegetation 1989 | free 46782, manmade 23059, vegetation 6627, terrain 4302 |
| Rare | free 20949, manmade 8840, vegetation 2370, terrain 2288 | free 4470, manmade 4158, car 575, vegetation 489 |

Rare giảm 84.884 FP người đi bộ nhưng TP giảm từ 10.951 xuống 5.316. Nhãn trống trên GT người đi bộ tăng từ 18.368 lên 20.949. Cần kiểm tra mức phạt FP và hiệu chỉnh riêng lớp người đi bộ trên tập phát triển khác. Xe đạp thêm 8 TP nhưng tăng 144 FP. Xe máy vẫn chỉ có 9 TP và thêm 26 FP. Đây là số voxel, chưa đo được tỷ lệ phát hiện đối tượng hay số cảnh báo va chạm.

## Theo cảnh

| Cảnh | VRU mIoU % | Rare mIoU % | Δ mIoU | Δ xe đạp | Δ xe máy | Δ người đi bộ |
| --- | --- | --- | --- | --- | --- | --- |
| scene-0003 | 8.7415 | 9.6246 | +0.8831 | 0.0000 | 0.0000 | +2.8762 |
| scene-0012 | 5.6659 | 6.9909 | +1.3250 | 0.0000 | 0.0000 | 0.0000 |
| scene-0013 | 7.9970 | 8.8709 | +0.8739 | 0.0000 | 0.0000 | 0.0000 |
| scene-0014 | 7.3800 | 7.2604 | -0.1197 | 0.0000 | 0.0000 | 0.0000 |
| scene-0015 | 8.4027 | 9.2339 | +0.8312 | 0.0000 | 0.0000 | 0.0000 |
| scene-0016 | 7.2445 | 7.9710 | +0.7264 | 0.0000 | 0.0000 | +2.4416 |
| scene-0017 | 11.8872 | 12.1913 | +0.3041 | 0.0000 | -0.0592 | -1.4744 |
| scene-0018 | 12.6266 | 13.0546 | +0.4280 | +1.5055 | 0.0000 | -3.9054 |
| scene-0035 | 10.6488 | 12.3383 | +1.6894 | 0.0000 | 0.0000 | +6.8490 |
| scene-0036 | 14.2428 | 15.5262 | +1.2834 | -1.1196 | 0.0000 | +2.9547 |
| scene-0038 | 8.6903 | 9.7631 | +1.0728 | 0.0000 | +0.1267 | -0.6774 |
| scene-0039 | 9.7520 | 11.7358 | +1.9838 | 0.0000 | 0.0000 | +1.8662 |
| scene-0092 | 8.5552 | 9.8171 | +1.2619 | 0.0000 | 0.0000 | +11.1123 |
| scene-0093 | 9.1662 | 10.4736 | +1.3074 | 0.0000 | 0.0000 | +4.7261 |
| scene-0094 | 10.8098 | 11.5486 | +0.7388 | 0.0000 | 0.0000 | +1.6765 |
| scene-0095 | 13.6145 | 14.2731 | +0.6585 | 0.0000 | 0.0000 | +0.3002 |
| scene-0096 | 10.7172 | 12.2776 | +1.5604 | 0.0000 | 0.0000 | +3.6292 |
| scene-0097 | 7.9167 | 9.8595 | +1.9429 | 0.0000 | 0.0000 | +3.8696 |
| scene-0098 | 8.4946 | 9.0455 | +0.5510 | 0.0000 | 0.0000 | +2.7567 |
| scene-0099 | 9.3370 | 10.7256 | +1.3886 | 0.0000 | 0.0000 | -0.6211 |
| scene-0100 | 12.1965 | 13.2158 | +1.0193 | 0.0000 | 0.0000 | +0.8227 |
| scene-0101 | 11.2878 | 12.3074 | +1.0196 | 0.0000 | 0.0000 | -3.9073 |
| scene-0102 | 8.7520 | 9.2508 | +0.4988 | 0.0000 | 0.0000 | -2.8745 |

## nuScenes mini · 81 frame

Phép đo phản hồi tính từ lịch cấp gói. Độ trễ trình duyệt và EPE trên Trainval chưa được đo trong lượt này.

| Mô hình | mIoU % | Xe đạp % | Xe máy % | Người đi bộ % | EPE m/s | ADE m | FDE m | p95 ms | Trễ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VRU | 10.6326 | 0.0000 | 0.0087 | 13.6296 | 0.54025 | 0.50383 | 0.74292 | 74.84 | 0 |
| Rare | 11.3374 | 0.0000 | 0.0780 | 14.2836 | 0.53602 | 0.50171 | 0.74206 | 72.25 | 0 |

## Dữ liệu nguồn

- `work/lab-next4/trainval_part01.json`
- `work/lab-next5/eval-pQkNCQ/part01.json`
- `work/lab-next5/eval-pQkNCQ/mini.json`
- `work/lab-next5/run.log`
- VRU `19142423601b72cd08e007b30cfb14215ed77903ca386fd61d0e075b2caf1225`
- Rare `8b61b815d159fd0eab2250ab1944b301c9ba12b7b2113906b1be866b34459d18`

