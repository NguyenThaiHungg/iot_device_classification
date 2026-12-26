# BÁO CÁO GIAI ĐOẠN 2: THỰC NGHIỆM, ĐÁNH GIÁ & SO SÁNH MÔ HÌNH
## Đề tài: Phân loại thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Chiến lược kiểm thử:** Time-based Split 20 ngày (16 ngày Train / 2 ngày Validation / 2 ngày Test)

---

> **Quy ước Macro F1:** Macro F1, Macro Precision và Macro Recall trong `reports/benchmark_results.csv` được tính trên **toàn bộ 28 nhãn cố định** từ metadata. Trong 2 ngày Test (`16-10-11.csv`, `16-10-12.csv`), chỉ **18/28 lớp** có mẫu (`support > 0`); 10 lớp vắng mặt nhận F1 = `0.00`. Vì vậy báo cáo trình bày song song cả **Macro F1 (28 nhãn)** và **Macro F1 (18 lớp có mặt)**. Latency là phép đo CPU host, không phải router đích.

## 1. Tổng quan Thực nghiệm Giai đoạn 2

- **Tập Train (16 ngày: `16-09-23` → `16-10-08`):** `983,108` mẫu cửa sổ 10s (`13,544,056` gói tin).
- **Tập Validation (2 ngày: `16-10-09`, `16-10-10`):** `103,388` mẫu cửa sổ 10s (`901,179` gói tin).
- **Tập Test (2 ngày: `16-10-11`, `16-10-12`):** `86,935` mẫu cửa sổ 10s (`6,615,819` gói tin).
- **Số nhãn phân loại:** **28 nhãn** thiết bị (`18` lớp có mặt trong Test) và **9 nhóm Category** (cả `9` nhóm đều có mặt trong Test).
- **Số mô hình thử nghiệm:** 7 mô hình (2 Baselines + 5 giải thuật ML đại diện).
- **Tổng thời gian chạy `evaluate_all.py`:** `1247.30 giây`.

---

## 2. Bảng Tổng kết Kết quả Benchmark Toàn diện

Nguồn: `reports/benchmark_results.csv` (gồm cả Macro F1 trên các lớp có mặt).

| Nhóm | Mô hình | Val Macro F1 (16 có mặt) | Accuracy | Balanced Acc | Macro Prec (28) | Macro Rec (28) | Macro F1 (28) | Macro F1 (18 có mặt) | Weighted F1 | Train Time | Latency (µs/mẫu) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Trivial Baseline** | Dummy (Majority) | 1.79% | 15.94% | 5.56% | 0.57% | 3.57% | 0.98% | 1.53% | 4.38% | 0.20s | 0.02 µs |
| **Linear Baseline** | Logistic Regression | 61.45% | 76.88% | 52.62% | 37.76% | 33.83% | 34.86% | 54.23% | 77.10% | 424.80s | 0.43 µs |
| **Single Tree** | Decision Tree | 91.16% | 96.13% | 83.32% | 54.65% | 53.57% | 53.85% | 83.77% | 96.52% | 4.40s | 0.35 µs |
| **Ensemble (Bagging)** | Random Forest ⭐ | 95.45% | 97.27% | 87.73% | 61.09% | 56.40% | 57.59% | 89.59% | 97.51% | 78.23s | 12.71 µs |
| **Ensemble (Boosting)** | XGBoost | 94.90% | 96.87% | 87.65% | 60.20% | 56.35% | 57.39% | 89.28% | 97.17% | 274.68s | 9.21 µs |
| **Instance-based** | KNN (k=5) | 89.00% | 94.56% | 84.21% | 57.70% | 54.14% | 54.52% | 84.81% | 94.69% | 4.36s | 478.21 µs |
| **Neural Network** | MLP (Neural Net) | 93.60% | 96.53% | 85.90% | 58.83% | 55.22% | 56.18% | 87.40% | 96.77% | 345.85s | 1.56 µs |

Random Forest được chọn vì có Macro F1 cao nhất trên **Validation**; Test không tham gia chọn mô hình.

*Lưu ý về thời gian:* Train time và latency là phép đo một lần trên máy cá nhân, thay đổi nhiều theo tải máy (cùng cấu hình Random Forest mất 78 giây trong `evaluate_all.py` nhưng 13 giây trong `tune_and_prune.py`), nên chỉ dùng để so sánh tương đối.

---

## 3. Phân tích Khoa học & Thảo luận Kết quả

### 3.1 Ý nghĩa của 2 Mô hình Baseline
1. **DummyClassifier (`15.94%` Acc, `0.98%` Macro F1):** Xác nhận việc đoán theo lớp đa số hoàn toàn thất bại trên không gian 28 lớp mất cân bằng.
2. **Logistic Regression (`76.88%` Acc, `34.86%` Macro F1):** Mô hình tuyến tính kém rõ rệt so với các mô hình cây phi tuyến (`+22.73` điểm Macro F1 ở Random Forest).

### 3.2 So sánh giữa Random Forest và XGBoost
- **Random Forest (Default):** Cao hơn trên Validation (**95.45%** so với 94.90% Macro F1, 16 lớp có mặt) nên được chọn. Trên Test cũng nhỉnh hơn: Accuracy **97.27%** so với 96.87%, Macro F1 **89.59%** so với 89.28% (18 lớp có mặt).
- **XGBoost (Default):** Điểm rất sát Random Forest, file nhỏ hơn hơn 40 lần (**7.37 MB** so với `318.76 MB`) và latency thấp hơn trong lần đo này (`9.21 µs` so với `12.71 µs`). Phù hợp khi cần triển khai gọn.

### 3.3 Phân tích Đánh đổi Kỹ thuật (Engineering Trade-off)

| Tiêu chí kỹ thuật | Decision Tree (Full 13) | Random Forest | XGBoost |
| :--- | :---: | :---: | :---: |
| **Độ trễ suy diễn (CPU host)** | **0.35 µs / mẫu** | 12.71 µs / mẫu | 9.21 µs / mẫu |
| **Dung lượng artifact** | **1.02 MB** | 318.76 MB | **7.37 MB** |
| **Accuracy / Macro F1 (28)** | 96.13% / 53.85% | **97.27% / 57.59%** | 96.87% / 57.39% |
| **Macro F1 (18 lớp có mặt)** | 83.77% | **89.59%** | 89.28% |
| **RAM / Latency trên router đích** | Chưa đo | Chưa đo | Chưa đo |

*(Lưu ý: `knn_k5.joblib` nặng **225.02 MB** và chậm nhất với `478.21 µs/mẫu`, không phù hợp triển khai thực tế.)*

### 3.4 Phân tích một số lớp hiếm (thí nghiệm mất cân bằng)
Nguồn: `reports/imbalance_per_class_comparison.csv` và `reports/imbalance_experiment_results.csv`.

| Thiết bị | Train / Test | DT Default | DT Balanced | RF Default | RF Balanced | XGB Default | XGB Balanced |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Android Phone` | 1,439 / 408 | 16.69% | 25.83% | 22.22% | 36.74% | 25.45% | 41.02% |
| `Samsung Galaxy Tab` | 21,725 / 1,965 | 73.83% | 53.48% | 82.12% | 76.59% | 79.05% | 75.13% |
| `NEST Protect smoke alarm` | 73 / 4 | 44.44% | 4.35% | 85.71% | 4.38% | 85.71% | 4.38% |
| `Withings Smart scale` | 115 / 13 | 50.00% | 56.41% | 81.82% | 75.00% | 83.33% | 71.43% |
| `Belkin Wemo switch` | 14,315 / 1,579 | 80.97% | 81.63% | 82.77% | 83.50% | 82.10% | 82.41% |
| `Belkin wemo motion sensor` | 16,556 / 1,653 | 75.66% | 62.67% | 77.36% | 77.87% | 75.84% | 74.61% |

- **`class_weight="balanced"` / `sample_weight`:** Không được chọn vì làm giảm Macro F1 trên Validation (16 lớp có mặt) ở cả ba mô hình: `DT 91.16% → 82.56%`, `RF 95.45% → 86.75%`, `XGB 94.90% → 86.22%`. Trên Test, trọng số giúp `Android Phone` (RF `22.22% → 36.74%`) nhưng làm `NEST Protect smoke alarm` giảm mạnh (`85.71% → 4.38%`, chỉ có 4 mẫu Test).
- **Lớp yếu:** `Android Phone` chỉ có Recall **12.99%** (261/408 mẫu bị nhầm thành `Samsung Galaxy Tab`), `Belkin wemo motion sensor` có Recall **65.82%** (559/1,653 mẫu bị nhầm thành `Belkin Wemo switch`). Xem đủ 28 lớp trong [reports/per_class_results.csv](reports/per_class_results.csv).
- Ở cấp **Category (9 nhóm)**, Random Forest đạt **98.14% Accuracy**, **96.73% Balanced Accuracy** và **96.00% Macro F1**.
- **Mẫu lặp giữa Train và Test:** **89.32%** mẫu Test (77,654/86,935) có bộ 13 đặc trưng trùng với ít nhất một mẫu Train. Tập dữ liệu vẫn chia đúng theo ngày, nên đây không phải lỗi chia dữ liệu; nguyên nhân có thể là thiết bị IoT lặp lại cùng một kiểu lưu lượng. Accuracy (Test) tách theo hai nhóm:

| Mô hình | Mẫu đã gặp trong Train (77,654) | Mẫu mới (9,281) | Toàn bộ Test |
| :--- | :---: | :---: | :---: |
| Random Forest | 98.03% | 90.95% | 97.27% |
| XGBoost | 97.97% | 87.65% | 96.87% |
| MLP (Neural Net) | 97.72% | 86.60% | 96.53% |
| Decision Tree | 97.72% | 82.83% | 96.13% |
| Decision Tree Top 8 (Edge) | 97.77% | 80.45% | 95.93% |

Accuracy chung chủ yếu phản ánh các mẫu lặp lại. Trên mẫu mới, Random Forest giữ điểm tốt nhất (90.95%), còn Decision Tree Top 8 giảm mạnh nhất (80.45%). Hai nhóm có thể khác nhau về tỷ lệ thiết bị, nên chênh lệch không chỉ do việc lặp mẫu. Nguồn: `reports/repeat_analysis.csv` (chạy `analyze_repeats.py`).

### 3.5 Độ quan trọng đặc trưng (Feature Importance trên 16 ngày Train)
Nguồn: `reports/feature_importance_train.csv`. Top 8 đặc trưng quan trọng nhất lần lượt là:
1. `size_max` (`0.1574`)
2. `size_mean` (`0.1344`)
3. `byte_count` (`0.1176`)
4. `size_min` (`0.1061`)
5. `size_std` (`0.1006`)
6. `pkt_count` (`0.0834`)
7. `has_http_https` (`0.0729`)
8. `tcp_ratio` (`0.0576`)

---

## 4. Các Tệp Artifacts đã xuất ra
1. **Bảng dữ liệu kết quả:** `reports/benchmark_results.csv`
2. **Kết quả từng lớp:** `reports/per_class_results.csv`; **thí nghiệm mất cân bằng:** `reports/imbalance_experiment_results.csv`, `reports/imbalance_per_class_comparison.csv`
3. **Biểu đồ:** `reports/figures/model_comparison.png`, `reports/figures/feature_importance.png`, `reports/figures/confusion_matrix_best.png`
4. **Mô hình tốt nhất (local):** `models/best_model.joblib` (Random Forest, 318.76 MB — loại khỏi Git qua `.gitignore`)
