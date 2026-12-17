# Student v10 · OCCFusion Urban Lab

## Phạm vi

V9 dùng checkpoint v8 với radar Gaussian và lân cận chéo. V10 giữ backbone và đầu hiệu chỉnh cũ, học thêm hai lớp tích chập 3×3 và đầu 1×1 theo 16 mức cao cho xe đạp, xe máy và người đi bộ. Đầu mới nhận 48 kênh đặc trưng và 24 kênh cảm biến, khởi tạo đầu ra bằng 0. Hàm mất mát tập trung vào voxel gần biên quyết định của v9 và bỏ qua nhãn 255. Huấn luyện 12 epoch trên 563 frame train, gồm 235 frame có xe đạp, 226 có xe máy và 493 có người đi bộ. Các nhóm có thể trùng nhau.

- V10a và b lưu ở epoch 6 và 12. Cả hai tăng recall người đi bộ nhưng làm giảm mIoU Part 1.
- V10c đến f dùng v10a với trọng số hiệu chỉnh giảm theo lớp. V10e cộng điểm cho ô có điểm LiDAR trực tiếp, làm tăng dự đoán thừa xe hai bánh. V10f chỉ dùng hình dạng cụm điểm theo chiều cao và mật độ ngang để điều chỉnh điểm. Đây là thử nghiệm hiệu chỉnh sau huấn luyện.
- Phần vận tốc mở rộng phạm vi bù khoảng trống tới hai ô dọc trục khi các ô liên tiếp có cùng lớp và độ cao. Giữ nguyên vận tốc có sẵn và quyết định dựa trên ít nhất hai ô liền kề. Phần cảnh báo chỉ hạ ưu tiên cột có một voxel ô tô hoặc rào chắn với hỗ trợ yếu. Bản đồ và hàng đợi xem xét gốc vẫn giữ các trường hợp này.

## Đánh giá

So sánh trên 184 frame của 23 cảnh Part 1 có đủ cảm biến, tách khỏi mini. V9 được chạy lại để so khớp toàn bộ ma trận nhầm lẫn. Không có tập kiểm định độc lập mới sau các lần chọn cấu hình. Bootstrap 5.000 lần theo cảnh cho mức tăng mIoU của v10f là +0,00459 điểm phần trăm, khoảng 95% từ −0,00224 đến +0,01122. Chưa đủ bằng chứng cho cải thiện tổng quát.

Recall xe đạp và xe máy tăng lần lượt một và hai voxel đúng nhưng FP tăng 96 và 210 voxel. Người đi bộ thêm 78 voxel đúng, giảm 158 voxel FP. Đây là số voxel, không phải số người hoặc xe. Mini giảm mIoU 11,51926% xuống 11,50299%. EPE trên các voxel đang chuyển động giảm từ 3,01448 xuống 3,01338 m/s, EPE nhóm đang dừng giữ nguyên 0,14596 m/s.

Ưu tiên trên hành lang dịch ngang giảm 2 FP, không phát sinh FN mới. Cảnh báo thô không thay đổi. Hành lang gốc không có ca dương, không suy ra mức độ an toàn ngoài thực tế. Chỉ phân tích dữ liệu, chờ kỹ sư duyệt, không tự triển khai.

## Chạy lại trong WSL

Từ thư mục gốc với môi trường rav25, .venv-web, Node của dự án, checkpoint v9 và các cache cũ. Lệnh bench tiếp tục các lượt chưa đủ kết quả. Đầu ra lưu ở work/lab-next13. Chạy từng lệnh khi GPU rảnh.

```bash
export PATH="$PWD/.cache/toolchains/node/bin:$PATH"
bash tools/run_student_v10.sh bench
"$HOME/.venvs/rav25/bin/python" -m tools.urban_lab.verify_v10 work/lab-next13/v10f
bash tools/run_student_v10.sh loaded v9
bash tools/run_student_v10.sh loaded v10f
bash tools/run_student_v10.sh report
```

Xem [bảng 16 lớp, ba chân trời, GPU và E2E](../work/lab-next13/comparison.md) và [đối chiếu từng chế độ cảnh báo](../work/lab-next13/audit.json). Nếu E2E lỗi, vẫn chạy report để giữ số đo lỗi. Mỗi lần đo dùng thư mục QA riêng. Thử nghiệm Next.js lặp 81 frame đã chuẩn bị trên GPU, vẫn chạy suy luận tại từng nhịp. Không dùng lại kết quả dự đoán.
