# nuScenes Trainval Part 1 · Baseline và VRU

184 token khác nhau, 23 cảnh validation ngoài mini, stride 5. Chỉ tính các gói đủ dữ liệu trong Part 1 trên tổng số 1.203 frame của index. Đã đối chiếu SHA-256 hai checkpoint và cộng lại từng ô ma trận nhầm lẫn từ 23 cảnh. mIoU lấy trung bình 16 lớp sau khi gộp voxel, không lấy trung bình các cảnh. 21/23 cảnh tăng mIoU.

| Chỉ số | Baseline % | VRU % | Δ điểm % |
| --- | --- | --- | --- |
| occupancy_iou | 35.403 | 36.590 | +1.187 |
| semantic_miou | 11.369 | 12.000 | +0.632 |

## IoU từng lớp và số voxel

Các cột có mũi tên theo thứ tự Baseline → VRU. TP là đúng lớp, FP là dự đoán thừa, FN là bỏ sót. Các số đếm là voxel, không phải số đối tượng.

| Lớp | GT | IoU cũ % | IoU mới % | Δ điểm % | TP | FP | FN | Precision % | Recall % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| barrier | 61522 | 5.297 | 5.486 | +0.189 | 4629 → 4829 | 25874 → 26502 | 56893 → 56693 | 15.176 → 15.413 | 7.524 → 7.849 |
| bicycle | 4855 | 0.320 | 1.210 | +0.890 | 20 → 68 | 1392 → 765 | 4835 → 4787 | 1.416 → 8.163 | 0.412 → 1.401 |
| bus | 26800 | 10.750 | 9.847 | -0.903 | 8243 → 8774 | 49881 → 62305 | 18557 → 18026 | 14.182 → 12.344 | 30.757 → 32.739 |
| car | 197085 | 16.003 | 17.594 | +1.591 | 92749 → 88385 | 382501 → 305272 | 104336 → 108700 | 19.516 → 22.452 | 47.060 → 44.846 |
| construction_vehicle | 30830 | 11.231 | 10.745 | -0.485 | 4615 → 4771 | 10263 → 13571 | 26215 → 26059 | 31.019 → 26.011 | 14.969 → 15.475 |
| motorcycle | 1007 | 0.000 | 0.568 | +0.568 | 0 → 9 | 685 → 577 | 1007 → 998 | 0.000 → 1.536 | 0.000 → 0.894 |
| pedestrian | 44767 | 7.595 | 7.708 | +0.113 | 5717 → 10951 | 30507 → 97312 | 39050 → 33816 | 15.782 → 10.115 | 12.771 → 24.462 |
| traffic_cone | 17177 | 4.528 | 4.023 | -0.505 | 851 → 747 | 1616 → 1390 | 16326 → 16430 | 34.495 → 34.956 | 4.954 → 4.349 |
| trailer | 3980 | 0.000 | 0.000 | 0.000 | 0 → 0 | 805 → 533 | 3980 → 3980 | 0.000 → 0.000 | 0.000 → 0.000 |
| truck | 84268 | 13.730 | 14.647 | +0.918 | 16310 → 17291 | 34526 → 33780 | 67958 → 66977 | 32.084 → 33.857 | 19.355 → 20.519 |
| driveable_surface | 1856638 | 26.102 | 28.503 | +2.401 | 1005708 → 920258 | 1996372 → 1372009 | 850930 → 936380 | 33.500 → 40.146 | 54.168 → 49.566 |
| other_flat | 93557 | 5.710 | 8.272 | +2.562 | 7014 → 11589 | 29287 → 46545 | 86543 → 81968 | 19.322 → 19.935 | 7.497 → 12.387 |
| sidewalk | 523336 | 10.810 | 10.871 | +0.060 | 126538 → 110537 | 647203 → 493515 | 396798 → 412799 | 16.354 → 18.299 | 24.179 → 21.122 |
| terrain | 1072747 | 15.876 | 16.079 | +0.204 | 269006 → 260383 | 621719 → 546625 | 803741 → 812364 | 30.201 → 32.265 | 25.076 → 24.273 |
| manmade | 1835301 | 23.351 | 24.329 | +0.978 | 791946 → 642128 | 1556194 → 804062 | 1043355 → 1193173 | 33.727 → 44.401 | 43.151 → 34.988 |
| vegetation | 1587981 | 30.598 | 32.124 | +1.526 | 819002 → 744985 | 1088630 → 731106 | 768979 → 842996 | 42.933 → 50.470 | 51.575 → 46.914 |

## Phân tích lỗi trên ba lớp ưu tiên

### bicycle · 16 cảnh có GT

VRU dự đoán đúng ít nhất một voxel ở 2 cảnh. IoU tăng ở 2 cảnh có GT.

| Mô hình | Nhãn dự đoán nhầm trên GT của lớp | Nguồn GT của các FP |
| --- | --- | --- |
| Baseline | manmade 1091, free 990, car 624, vegetation 498 | free 436, manmade 229, car 226, vegetation 148 |
| VRU | free 1442, manmade 743, pedestrian 551, sidewalk 447 | free 227, manmade 150, vegetation 135, car 79 |

### motorcycle · 6 cảnh có GT

VRU dự đoán đúng ít nhất một voxel ở 2 cảnh. IoU tăng ở 2 cảnh có GT.

| Mô hình | Nhãn dự đoán nhầm trên GT của lớp | Nguồn GT của các FP |
| --- | --- | --- |
| Baseline | car 275, manmade 233, free 201, sidewalk 127 | free 175, terrain 127, manmade 127, vegetation 84 |
| VRU | free 318, car 240, sidewalk 110, pedestrian 101 | free 154, manmade 110, vegetation 98, car 67 |

### pedestrian · 20 cảnh có GT

VRU dự đoán đúng ít nhất một voxel ở 19 cảnh. IoU tăng ở 10 cảnh có GT.

| Mô hình | Nhãn dự đoán nhầm trên GT của lớp | Nguồn GT của các FP |
| --- | --- | --- |
| Baseline | free 14757, manmade 13202, vegetation 3367, car 3040 | free 15504, manmade 7188, terrain 1214, sidewalk 1115 |
| VRU | free 18368, manmade 6918, car 2218, vegetation 1989 | free 46782, manmade 23059, vegetation 6627, terrain 4302 |

Xe đạp và xe máy vẫn mất phần lớn voxel vào lớp trống, ô tô, người đi bộ hoặc công trình. VRU tăng recall người đi bộ nhưng số dự đoán thừa tăng nhanh hơn số dự đoán đúng. Chỉ riêng nền trống và công trình tạo 69.841 FP người đi bộ. Chưa thể kết luận nguyên nhân do che khuất, kích thước hay nhiễu cảm biến từ ma trận gộp.

## Từng cảnh

Các cột Δ tính bằng điểm phần trăm. GT vắng và không dự đoán được quy ước IoU bằng 0 theo evaluator. Không dùng các cảnh này để huấn luyện.

| Cảnh | mIoU cũ % | mIoU mới % | Δ mIoU | Δ xe đạp | Δ xe máy | Δ người đi bộ |
| --- | --- | --- | --- | --- | --- | --- |
| scene-0003 | 8.709 | 8.741 | +0.033 | 0.000 | 0.000 | -0.555 |
| scene-0012 | 5.637 | 5.666 | +0.029 | 0.000 | 0.000 | 0.000 |
| scene-0013 | 7.313 | 7.997 | +0.684 | 0.000 | 0.000 | 0.000 |
| scene-0014 | 7.293 | 7.380 | +0.087 | 0.000 | 0.000 | 0.000 |
| scene-0015 | 8.538 | 8.403 | -0.136 | 0.000 | 0.000 | 0.000 |
| scene-0016 | 7.288 | 7.245 | -0.044 | 0.000 | 0.000 | +2.005 |
| scene-0017 | 10.366 | 11.887 | +1.521 | 0.000 | +0.538 | +1.634 |
| scene-0018 | 11.283 | 12.627 | +1.343 | +8.382 | 0.000 | +1.480 |
| scene-0035 | 9.699 | 10.649 | +0.950 | 0.000 | 0.000 | -0.519 |
| scene-0036 | 12.354 | 14.243 | +1.888 | +5.971 | 0.000 | -1.645 |
| scene-0038 | 7.616 | 8.690 | +1.074 | 0.000 | +2.454 | -0.033 |
| scene-0039 | 8.961 | 9.752 | +0.791 | -0.548 | 0.000 | +1.471 |
| scene-0092 | 8.265 | 8.555 | +0.291 | 0.000 | 0.000 | -3.897 |
| scene-0093 | 9.115 | 9.166 | +0.051 | 0.000 | 0.000 | -2.171 |
| scene-0094 | 9.465 | 10.810 | +1.344 | 0.000 | 0.000 | +1.836 |
| scene-0095 | 11.463 | 13.615 | +2.152 | 0.000 | 0.000 | +2.475 |
| scene-0096 | 9.463 | 10.717 | +1.254 | 0.000 | 0.000 | +0.367 |
| scene-0097 | 7.848 | 7.917 | +0.069 | 0.000 | 0.000 | -0.093 |
| scene-0098 | 8.098 | 8.495 | +0.397 | 0.000 | 0.000 | -1.888 |
| scene-0099 | 8.932 | 9.337 | +0.405 | 0.000 | 0.000 | -0.599 |
| scene-0100 | 11.620 | 12.196 | +0.577 | 0.000 | 0.000 | +0.591 |
| scene-0101 | 10.667 | 11.288 | +0.621 | 0.000 | 0.000 | +4.291 |
| scene-0102 | 8.297 | 8.752 | +0.455 | 0.000 | 0.000 | +3.728 |

## Phép thử tiếp theo

Giữ VRU làm đối chứng. Tăng cơ hội lấy mẫu có xe hai bánh trong train, giảm nhầm người đi bộ trên nền bằng cách phạt dự đoán sai có xác suất cao. Chạy lại trên đúng 184 token, kiểm tra cả recall và precision. Part 1 đã được dùng để phân tích lỗi nên cần xác nhận trên cảnh mới ngoài Part 1. Chưa có kết quả mô hình thử nghiệm.

Nguồn `work/lab-next4/trainval_part01.json`.

- Baseline `6646a7a34ad1db757b2add657aa99a7bbdc939f1ffe3e640906345d6aaa5216d`
- VRU `19142423601b72cd08e007b30cfb14215ed77903ca386fd61d0e075b2caf1225`

