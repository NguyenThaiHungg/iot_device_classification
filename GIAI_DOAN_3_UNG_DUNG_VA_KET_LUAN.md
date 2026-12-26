# BÁO CÁO GIAI ĐOẠN 3: TỐI ƯU HÓA, XÂY DỰNG ỨNG DỤNG THỰC TẾ & KẾT LUẬN
## Đề tài: Phân loại thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Sản phẩm:** Ứng viên mô hình Edge Top 8 và Web Dashboard mô phỏng phân loại lưu lượng IoT (20 ngày Time-based Split)

> Các Macro F1 trong bảng CSV được tính trên **28 nhãn cố định** theo `data_preprocessed/dataset_metadata.json`. Trong 2 ngày Test (`16-10-11.csv`, `16-10-12.csv`), chỉ **18/28 lớp** thực sự xuất hiện; 10 lớp vắng mặt nhận F1 = `0.00`.

---

## 1. Tối ưu hóa Mô hình & Rút gọn Đặc trưng (Feature Pruning)

### 1.1 Mục tiêu kỹ thuật
Giảm số lượng đặc trưng đầu vào để mô hình nhẹ hơn, fit/suy diễn nhanh hơn khi hướng tới triển khai trên Router gia đình hoặc Gateway (Raspberry Pi, OpenWrt) nhưng vẫn duy trì độ chính xác cao (`>95%`).

### 1.2 Quy trình tuning & kết quả Validation (`16-10-09`, `16-10-10`)
- **Siêu tham số:** Được tìm bằng RandomizedSearchCV (3-fold ForwardDaySplit, `n_iter=8`) trên **4 ngày cuối tập Train** (`16-10-05` → `16-10-08`, `243,960` mẫu).
  - Mỗi bộ tham số tìm được phải thắng cấu hình mặc định trên Validation mới được dùng:

| Mô hình | Cấu hình | Val Accuracy | Val Macro F1 (16 lớp có mặt) | Được chọn |
| :--- | :--- | :---: | :---: | :---: |
| Random Forest | Default | 97.94% | 95.45% | ✅ |
| Random Forest | Tuned | 97.06% | 86.78% |  |
| Decision Tree | Default | 97.38% | 91.16% |  |
| Decision Tree | Tuned | 97.38% | 91.17% | ✅ |

  - Random Forest giữ cấu hình mặc định (`n_estimators=100`, `max_depth=20`); bản tuning có CV tốt nhất 59.91% (28 nhãn) nhưng kém hơn rõ trên Validation. Decision Tree dùng bản tuning (`max_depth=15`, `min_samples_split=10`, `min_samples_leaf=2`), chênh lệch với mặc định không đáng kể.
- **So sánh rút gọn đặc trưng trên tập Validation** (`reports/feature_pruning_validation_results.csv`):

| Bộ đặc trưng | Số lượng | RF Val Acc | RF Val Macro F1 (16 lớp có mặt) | DT Val Acc | DT Val Macro F1 (16 lớp có mặt) | RF Fit Time | DT Fit Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full 13 Features | 13 | 97.94% | 95.45% | 97.38% | 91.17% | 12.7s | 1.8s |
| Top 8 Features | 8 | 97.83% | 95.71% | 97.52% | 94.25% | 42.7s | 3.7s |
| Top 5 Minimal Features | 5 | 96.54% | 93.30% | 96.02% | 81.24% | 79.6s | 3.2s |

**Top 8 đặc trưng:** `size_max`, `size_mean`, `byte_count`, `size_min`, `size_std`, `pkt_count`, `has_http_https`, `tcp_ratio`.

### 1.3 Đánh giá cuối trên tập Test (`16-10-11`, `16-10-12`)
Nguồn: `reports/hyperparameter_tuning_final_test_results.csv` và `models/edge_model_metadata.json`.

| Mô hình cuối (cấu hình) | Accuracy | Macro F1 (18 lớp có mặt) | Macro F1 (28 nhãn) | Final Fit Time | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest Full 13 (Default) | 97.27% | 89.59% | 57.59% | 12.7s | 318.76 MB |
| Decision Tree Full 13 (Tuned) | 96.12% | 83.73% | 53.83% | 1.8s | 1.01 MB |
| Decision Tree Top 8 Edge (Tuned) | 95.93% | 85.58% | 55.02% | 3.5s | **1.07 MB (1,095.8 KiB)** |

*Ghi chú:* Decision Tree Top 8 đạt Macro F1 cao hơn bản đủ 13 đặc trưng trên cả Validation (94.25% so với 91.17%) và Test (85.58% so với 83.73%), nên rút gọn không làm mất hiệu năng. Độ trễ trên router đích chưa được đo.

---

## 2. Ứng dụng Thực tế: IoT Sentinel Guard Dashboard

Mã nguồn nằm trong `application/`; dashboard mô phỏng phân loại trên các cửa sổ đã tiền xử lý từ `test.csv`:
- `application/app.py`: Flask backend API, **đọc động** số lớp từ `dataset_metadata.json`, thông số Edge từ `models/edge_model_metadata.json` và metric benchmark từ `reports/benchmark_results.csv` (không còn hardcode số liệu bản 3 ngày cũ).
- `application/templates/index.html`: Giao diện Dashboard tối (Dark mode), render động `{{ num_classes }}` (**28 lớp thiết bị**) và danh sách mô hình.
- `application/static/css/style.css` & `application/static/js/app.js`: Giao diện Glassmorphism và biểu đồ Chart.js.

### Các tính năng chính:
1. **Chuyển đổi chế độ Edge / Server:** Chọn nhanh giữa `Decision Tree Top 8 (Edge)`, `Decision Tree Full 13`, `Random Forest` và `XGBoost`.
2. **Phân loại & kiểm kê thiết bị mô phỏng:** Gán nhãn **28 lớp thiết bị** và **9 nhóm Category** (Audio/Media, Camera, Health/Wellness, Hub, Non-IoT, Printer, Sensor/Alarm, Smart Light, Smart Plug/Switch).
3. **So với nhãn thật:** Bảng hiện thiết bị dự đoán, thiết bị thực tế và kết quả đúng/sai của từng mẫu; API trả lỗi 400 kèm thông báo khi tham số sai.
4. **Cảnh báo confidence thấp:** Ngưỡng tin cậy tùy chỉnh (mặc định 60%) để đánh dấu mẫu cần kiểm tra.
5. **Trực quan hóa:** Biểu đồ Doughnut tỷ lệ nhóm thiết bị và Bar chart so sánh lưu lượng (Bytes/s, Pkts/s).

---

## 3. Thảo luận & Hướng phát triển

### 3.1 Đóng góp của Đồ án
1. **Pipeline chuẩn hóa 20 ngày không rò rỉ dữ liệu:** Tách rõ **Train (16 ngày) / Validation (2 ngày) / Test (2 ngày)**; `StandardScaler` chỉ fit trên Train (`983,108` mẫu).
2. **Đánh giá đa chiều, minh bạch:** So sánh 7 mô hình (2 baselines + 5 ML), phân tích rõ sự khác biệt giữa **Macro F1 (28 nhãn)** và **Macro F1 (18 lớp có mặt trong Test)**, thí nghiệm mất cân bằng lớp và cấp Category (`98.14%` Acc / `96.00%` Macro F1).
3. **Sản phẩm hoàn chỉnh & tự cập nhật:** Web Dashboard đọc động metadata/CSV sau mỗi lần train lại.

### 3.2 Hướng phát triển trong tương lai
- **Đánh giá thực tế trên phần cứng Edge:** Đo RAM, latency và thông lượng của `edge_decision_tree_top8.joblib` (hoặc mô hình cây giới hạn `max_depth` để nhỏ hơn `<300 KB`) trên Raspberry Pi / OpenWrt.
- **Mở rộng tập Test phủ đủ 28 lớp:** Kết hợp đánh giá rolling-window theo nhiều đợt 2 ngày để đảm bảo mọi thiết bị hiếm đều có mẫu test.
- **Hỗ trợ QUIC / HTTP/3 & chống nhiễu (Adversarial Robustness):** Bổ sung đặc trưng burst traffic và đánh giá khả năng chống chèn gói tin rác (Traffic Padding).
