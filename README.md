# Phân loại Thiết bị IoT trong mạng Smart Home bằng Machine Learning
### Đồ án môn học: NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính & An toàn thông tin

---

## 📌 Tổng quan dự án (Project Overview)
Dự án tập trung vào bài toán **nhận diện và phân loại thiết bị IoT** trong hệ thống mạng Smart Home dựa trên các đặc trưng thống kê lưu lượng mạng (Packet Metadata & Traffic Statistics) mà **không cần giải mã nội dung gói tin (Payload-agnostic)**, bảo toàn tính riêng tư và hoạt động hiệu quả ngay cả khi lưu lượng được mã hóa TLS/HTTPS.

- **Dữ liệu thực nghiệm:** Bộ dữ liệu đo kiểm thực tế [UNSW Smart Home IoT Traffic Dataset (IEEE TMC 2019)](https://iotanalytics.unsw.edu.au/iottraces) thu thập qua **20 ngày liên tục** (`16-09-23.csv` → `16-10-12.csv`).
- **Chiến lược phân chia theo thời gian (Time-based Split — 16 / 2 / 2 ngày):**
  - **Train (16 ngày):** `16-09-23.csv` → `16-10-08.csv` (`983,108` mẫu từ `13,544,056` gói tin). `StandardScaler` và `LabelEncoder` chỉ được fit trên tập Train.
  - **Validation (2 ngày):** `16-10-09.csv`, `16-10-10.csv` (`103,388` mẫu từ `901,179` gói tin) — dùng để chọn siêu tham số và rút gọn đặc trưng.
  - **Test cuối (2 ngày):** `16-10-11.csv`, `16-10-12.csv` (`86,935` mẫu từ `6,615,819` gói tin) — chỉ mở khi chấm điểm cuối.
- **Không gian nhãn:** **28 lớp thiết bị** (`device_classes`) và **9 nhóm thiết bị** (`category_classes`). Trong 2 ngày Test có **18/28 lớp** thực tế xuất hiện (`support > 0`) và đủ **9/9 nhóm** Category.
- **Ứng dụng:** Dashboard **IoT Sentinel Guard** (Flask + JavaScript + Chart.js) tự động đọc số lớp và chỉ số mô hình từ `data_preprocessed/dataset_metadata.json`, `models/edge_model_metadata.json` và `reports/benchmark_results.csv`.

> **Lưu ý về Macro F1 (28 nhãn):** Các script đánh giá cố định tính Macro F1 trên **đủ 28 nhãn** từ metadata (10 lớp không xuất hiện trong 2 ngày Test bị tính F1 = `0.00`). Vì vậy báo cáo này trình bày song song cả **Macro F1 (28 nhãn)** và **Macro F1 (18 lớp có mặt)**. Xem thêm [ghi chú chuẩn hóa Macro F1](reports/MACRO_F1_21_CLASS_NOTE.md).

---

## 📊 Tóm tắt kết quả thực nghiệm (20 ngày Time-based Split)

### 1. Benchmark các mô hình Machine Learning (Full 13 Features)
Nguồn: [reports/benchmark_results.csv](reports/benchmark_results.csv).

| Mô hình | Val Macro F1 (16 lớp có mặt) | Test Accuracy | Test Macro F1 (18 lớp có mặt) | Test Macro F1 (28 nhãn) | Weighted F1 | Train Time | Infer Latency | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** ⭐ | 95.45% | 97.27% | 89.59% | 57.59% | 97.51% | 78.23s | 12.71 µs | 318.76 MB |
| **XGBoost** | 94.90% | 96.87% | 89.28% | 57.39% | 97.17% | 274.68s | 9.21 µs | 7.37 MB |
| **MLP (Neural Net)** | 93.60% | 96.53% | 87.40% | 56.18% | 96.77% | 345.85s | 1.56 µs | 0.28 MB |
| **KNN (k=5)** | 89.00% | 94.56% | 84.81% | 54.52% | 94.69% | 4.36s | 478.21 µs | 225.02 MB |
| **Decision Tree** | 91.16% | 96.13% | 83.77% | 53.85% | 96.52% | 4.40s | 0.35 µs | 1.02 MB |
| **Logistic Regression** | 61.45% | 76.88% | 54.23% | 34.86% | 77.10% | 424.80s | 0.43 µs | 4.1 KB |
| **Dummy (Majority)** | 1.79% | 15.94% | 1.53% | 0.98% | 4.38% | 0.20s | 0.02 µs | 1.0 KB |

Mô hình được chọn bằng **Validation**; Test chỉ dùng để báo cáo.

*Lưu ý về thời gian:* Train time và latency là phép đo một lần trên máy cá nhân, thay đổi nhiều theo tải máy (cùng cấu hình Random Forest mất 78 giây trong `evaluate_all.py` nhưng 13 giây trong `tune_and_prune.py`), nên chỉ dùng để so sánh tương đối.

### 2. Tuning và rút gọn đặc trưng (Validation: `16-10-09`, `16-10-10`)
Nguồn: [reports/feature_pruning_validation_results.csv](reports/feature_pruning_validation_results.csv). Độ quan trọng đặc trưng được trích xuất trên toàn bộ tập Train 16 ngày ([reports/feature_importance_train.csv](reports/feature_importance_train.csv)), siêu tham số tìm qua CV 3-fold trên 4 ngày cuối tập Train (`16-10-05` → `16-10-08`).

| Bộ đặc trưng | Số lượng | RF Val Acc | RF Val Macro F1 (16 lớp có mặt) | DT Val Acc | DT Val Macro F1 (16 lớp có mặt) | RF Fit Time | DT Fit Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full 13 Features | 13 | 97.94% | 95.45% | 97.38% | 91.17% | 12.7s | 1.8s |
| Top 8 Features | 8 | 97.83% | 95.71% | 97.52% | 94.25% | 42.7s | 3.7s |
| Top 5 Minimal Features | 5 | 96.54% | 93.30% | 96.02% | 81.24% | 79.6s | 3.2s |

**Top 8 đặc trưng:** `size_max`, `size_mean`, `byte_count`, `size_min`, `size_std`, `pkt_count`, `has_http_https`, `tcp_ratio`.

Cấu hình tuning chỉ được dùng khi tốt hơn cấu hình mặc định trên Validation. Kết quả: Random Forest giữ cấu hình **mặc định** (95.45% so với 86.78% của bản tuning), Decision Tree dùng bản **tuning** (91.17% so với 91.16%, gần như bằng nhau).

### 3. Kết quả cuối trên tập Test (`16-10-11`, `16-10-12`)
Nguồn: [reports/hyperparameter_tuning_final_test_results.csv](reports/hyperparameter_tuning_final_test_results.csv).

| Mô hình cuối (cấu hình) | Accuracy | Macro F1 (18 lớp có mặt) | Macro F1 (28 nhãn) | Final Fit Time | Model Size |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Random Forest Full 13 (Default) | 97.27% | 89.59% | 57.59% | 12.7s | 318.76 MB |
| Decision Tree Full 13 (Tuned) | 96.12% | 83.73% | 53.83% | 1.8s | 1.01 MB |
| Decision Tree Top 8 Edge (Tuned) | 95.93% | 85.58% | 55.02% | 3.5s | **1.07 MB (1,095.8 KiB)** |

*Lưu ý:* Độ trễ CPU host và router đích (OpenWrt / Raspberry Pi) của artifact Edge Top 8 mới chưa được đo lại.

### 4. Thực nghiệm xử lý mất cân bằng lớp & phân loại cấp Category
Nguồn: [reports/imbalance_experiment_results.csv](reports/imbalance_experiment_results.csv) và [reports/imbalance_per_class_comparison.csv](reports/imbalance_per_class_comparison.csv).

- **`class_weight="balanced"` / `sample_weight`:** Không được chọn vì làm giảm Macro F1 trên Validation (16 lớp có mặt) ở cả ba mô hình: `DT 91.16% → 82.56%`, `RF 95.45% → 86.75%`, `XGB 94.90% → 86.22%`. Trên Test, trọng số giúp `Android Phone` (RF `22.22% → 36.74%`) nhưng làm `NEST Protect smoke alarm` giảm mạnh (`85.71% → 4.38%`, chỉ có 4 mẫu Test).
- **Lớp yếu:** `Android Phone` chỉ có Recall **12.99%** (261/408 mẫu bị nhầm thành `Samsung Galaxy Tab`), `Belkin wemo motion sensor` có Recall **65.82%** (559/1,653 mẫu bị nhầm thành `Belkin Wemo switch`). Xem đủ 28 lớp trong [reports/per_class_results.csv](reports/per_class_results.csv).
- **Phân loại theo Category (9 nhóm, Random Forest):** Đạt **98.14% Accuracy**, **96.73% Balanced Accuracy** và **96.00% Macro F1**.

### 5. Mẫu lặp giữa Train và Test
**89.32%** mẫu Test (77,654/86,935) có bộ 13 đặc trưng trùng với ít nhất một mẫu Train. Tập dữ liệu vẫn chia đúng theo ngày, nên đây không phải lỗi chia dữ liệu; nguyên nhân có thể là thiết bị IoT lặp lại cùng một kiểu lưu lượng. Accuracy (Test) tách theo hai nhóm:

| Mô hình | Mẫu đã gặp trong Train (77,654) | Mẫu mới (9,281) | Toàn bộ Test |
| :--- | :---: | :---: | :---: |
| Random Forest | 98.03% | 90.95% | 97.27% |
| XGBoost | 97.97% | 87.65% | 96.87% |
| MLP (Neural Net) | 97.72% | 86.60% | 96.53% |
| Decision Tree | 97.72% | 82.83% | 96.13% |
| Decision Tree Top 8 (Edge) | 97.77% | 80.45% | 95.93% |

Accuracy chung chủ yếu phản ánh các mẫu lặp lại. Trên mẫu mới, Random Forest giữ điểm tốt nhất (90.95%), còn Decision Tree Top 8 giảm mạnh nhất (80.45%). Hai nhóm có thể khác nhau về tỷ lệ thiết bị, nên chênh lệch không chỉ do việc lặp mẫu.

Nguồn: `reports/repeat_analysis.csv` (chạy `analyze_repeats.py`).

---

## 📁 Cấu trúc thư mục (Directory Structure)

```
├── application/                         # Mã nguồn Web Dashboard IoT Sentinel Guard
│   ├── app.py                           # Flask backend API (đọc động metric & số lớp)
│   ├── static/                          # CSS giao diện & JS xử lý biểu đồ Chart.js
│   └── templates/index.html             # Giao diện HTML Dashboard (động Jinja2)
├── course/                              # Tài liệu môn học & Notebook phân tích
├── dataset/                             # Danh sách thiết bị & 20 file CSV/ZIP gốc
├── data_preprocessed/                   # Dữ liệu train/val/test & scaler/encoder (28 classes)
│   ├── train.csv                        # Train (16 ngày: 23/09–08/10, 983,108 mẫu)
│   ├── val.csv                          # Validation (2 ngày: 09–10/10, 103,388 mẫu)
│   ├── test.csv                         # Test (2 ngày: 11–12/10, 86,935 mẫu)
│   ├── dataset_metadata.json            # Metadata phân chia & danh sách 28 lớp
│   ├── scaler.joblib                    # StandardScaler fit chỉ trên tập Train
│   ├── label_encoder.joblib             # LabelEncoder (28 classes)
│   └── category_encoder.joblib          # Category Encoder (9 classes)
├── models/                              # Các mô hình đã huấn luyện (.joblib)
│   ├── edge_decision_tree_top8.joblib   # Edge Top 8 (1.07 MB)
│   ├── edge_model_metadata.json         # Metadata mô hình Edge Top 8
│   ├── xgboost.joblib                   # XGBoost Full 13 (7.37 MB)
│   ├── decision_tree.joblib             # Decision Tree Full 13 (1.02 MB)
│   └── ...                              # Các file >100 MB được loại khỏi Git
├── reports/                             # Biểu đồ đánh giá & kết quả CSV
│   ├── benchmark_results.csv            # Kết quả benchmark 7 mô hình
│   ├── feature_importance_train.csv     # Feature importance trên 16 ngày Train
│   ├── feature_pruning_validation_results.csv
│   ├── hyperparameter_tuning_final_test_results.csv
│   ├── per_class_results.csv            # Precision/Recall/F1 từng lớp của mô hình được chọn
│   ├── repeat_analysis.csv              # Accuracy trên mẫu đã gặp / mẫu mới
│   ├── imbalance_experiment_results.csv
│   ├── imbalance_per_class_comparison.csv
│   ├── MACRO_F1_21_CLASS_NOTE.md        # Ghi chú quy ước Macro F1 (cập nhật 28 lớp)
│   └── figures/                         # Biểu đồ PNG trực quan hóa
├── device_config.py                     # Bảng phân nhóm thiết bị dùng chung
├── metrics_utils.py                     # Macro F1 theo 28 nhãn và theo lớp có mặt
├── tests/                               # Test tự động (unittest)
├── preprocess.py                        # Pipeline tiền xử lý 20 ngày (16/2/2)
├── evaluate_all.py                      # Huấn luyện & đánh giá benchmark
├── tune_and_prune.py                    # Tuning (CV 4 ngày cuối) & Feature Pruning
├── analyze_repeats.py                   # Đo mẫu lặp giữa Train và Test
├── experiment_imbalance.py              # Thực nghiệm mất cân bằng & Category-level
├── requirements.txt                     # Danh sách thư viện Python cần thiết
└── README.md                            # Hướng dẫn dự án
```

---

## 🚀 Hướng dẫn cài đặt và sử dụng (Getting Started)

### 1. Cài đặt môi trường
Sử dụng **Python 3.12** (phiên bản thư viện được khóa trong `requirements.txt`):

```bash
git lfs install
git clone https://github.com/NguyenThaiHungg/iot_device_classification.git
cd iot_device_classification
pip install -r requirements.txt
```

Các file CSV gốc trong `dataset/` được lưu bằng [Git LFS](https://git-lfs.com) (khoảng 2 GB), cần cài Git LFS trước khi clone.

### 2. Tiền xử lý & huấn luyện lại (20 ngày Time-based Split)
> **Bắt buộc sau khi clone:** các file sinh ra dưới đây không có trong Git. Dashboard cần `random_forest.joblib`, vì vậy phải chạy ít nhất `preprocess.py` và `evaluate_all.py` trước khi mở dashboard.

| Script | File được tạo lại |
|---|---|
| `preprocess.py` | `data_preprocessed/train.csv`, `val.csv`, `test.csv` |
| `evaluate_all.py` | `models/random_forest.joblib`, `knn_k5.joblib`, `best_model.joblib` |
| `tune_and_prune.py` | `models/random_forest_final.joblib` |

```bash
python preprocess.py
python evaluate_all.py
python tune_and_prune.py
python experiment_imbalance.py
python analyze_repeats.py
```

### 3. Chạy test
```bash
python -m unittest discover tests
```

### 4. Khởi chạy Web Dashboard
```bash
cd application
python app.py
```
Truy cập vào trình duyệt tại: `http://localhost:5000`

---

## 🛡️ License
Dự án được thực hiện phục vụ mục đích học tập và nghiên cứu trong khuôn khổ môn học NT120.
