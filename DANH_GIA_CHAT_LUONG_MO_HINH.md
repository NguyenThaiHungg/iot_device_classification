# ĐÁNH GIÁ CHẤT LƯỢNG MÔ HÌNH MACHINE LEARNING & BỘ CÂU HỎI PHẢN BIỆN CHUYÊN SÂU
## Đề tài: Phân loại Thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Lớp:** NT120.R12 | **Đại học Công nghệ Thông tin (VNUHCM-UIT)**  
**Sinh viên thực hiện:** Nguyễn Duy Quốc Bảo (23520119) & Nguyễn Thái Hùng (24520613)  
**Cập nhật:** 26/12/2026 (20 ngày Time-based Split)

---

> Các kết quả tổng thể dưới đây lấy từ CSV mới nhất (`reports/*.csv`) sau khi train lại trên **20 ngày liên tục** (Train 16 ngày / Validation 2 ngày / Test 2 ngày), dùng **28 nhãn cố định** theo `data_preprocessed/dataset_metadata.json`. `StandardScaler` chỉ fit trên tập Train.

## 📌 1. Tổng quan: Mô hình đạt được gì?

1. **Đánh giá theo thời gian trên toàn bộ 20 ngày:**
   - **Benchmark Full 13:** **Random Forest (Default)** đạt **97.27% Accuracy / 57.59% Macro F1 (28 nhãn) / 89.59% Macro F1 (18 lớp có mặt)**; **XGBoost (Default)** đạt **96.87% / 57.39% / 89.28%**.
   - **Tuning:** Random Forest giữ cấu hình mặc định vì bản tuning kém hơn trên Validation; Decision Tree Full 13 (tuning) đạt **96.12% Accuracy / 83.73% Macro F1 (18 lớp có mặt)** trên Test; **Decision Tree Top 8 (Edge)** đạt **95.93% / 85.58%**.
2. **Phương pháp luận vững chắc:** Triển khai **Time-based Split 16 / 2 / 2 ngày**, hoàn toàn tách biệt Validation và Test khỏi bước fit `StandardScaler`.
3. **Chiến lược triển khai kép (Dual-Deployment Strategy):**
   - **Edge candidate (Decision Tree Top 8):** artifact **1,095.8 KiB (1.07 MB)**, test cuối **95.93% Accuracy / 85.58% Macro F1 (18 lớp có mặt) / 55.02% (28 nhãn)**. Latency trên router đích chưa được đo lại.
   - **Server benchmark:** Random Forest (Default) cho Accuracy & Macro F1 cao nhất (**97.27% / 57.59% / 89.59%**), nhưng nặng **318.76 MB**; XGBoost gọn hơn rất nhiều (**7.37 MB**) với hiệu năng rất sát (**96.87% / 57.39% / 89.28%**).
4. **Hệ thống đánh giá toàn diện:** Đầy đủ 2 baseline (Dummy + Logistic Regression) và 5 mô hình ML đại diện, phân tích mất cân bằng lớp và cấp Category (**98.14% Accuracy / 96.00% Macro F1**).

---

## ⚠️ 2. Sáu Điểm Hạn Chế Kỹ Thuật Thực Tế

### 2.1 Mất cân bằng dữ liệu cực đoan giữa các lớp (Extreme Class Imbalance)
Một số thiết bị truyền liên tục 24/7 (Camera, Hub), trong khi thiết bị khác chỉ gửi vài gói tin khi có sự kiện. Số liệu F1 one-vs-rest từ `reports/imbalance_per_class_comparison.csv`:

| Thiết bị | Train / Test | DT mặc định | RF mặc định | XGBoost mặc định |
| :--- | :---: | :---: | :---: | :---: |
| `Android Phone` | 1,439 / 408 | 16.69% | 22.22% | 25.45% |
| `Samsung Galaxy Tab` | 21,725 / 1,965 | 73.83% | 82.12% | 79.05% |
| `NEST Protect smoke alarm` | 73 / 4 | 44.44% | 85.71% | 85.71% |
| `Withings Smart scale` | 115 / 13 | 50.00% | 81.82% | 83.33% |
| `Belkin Wemo switch` | 14,315 / 1,579 | 80.97% | 82.77% | 82.10% |
| `Belkin wemo motion sensor` | 16,556 / 1,653 | 75.66% | 77.36% | 75.84% |

**Lớp yếu:** `Android Phone` chỉ có Recall **12.99%** (261/408 mẫu bị nhầm thành `Samsung Galaxy Tab`), `Belkin wemo motion sensor` có Recall **65.82%** (559/1,653 mẫu bị nhầm thành `Belkin Wemo switch`). Xem đủ 28 lớp trong [reports/per_class_results.csv](reports/per_class_results.csv).

---

### 2.2 Hiện tượng trôi dạt dữ liệu theo thời gian (Temporal Shift & Missing Classes)
- Tập Train 16 ngày (`16-09-23` → `16-10-08`) mã hóa **28 lớp thiết bị**.
- Trong 2 ngày Test (`16-10-11`, `16-10-12`), chỉ có **18/28 lớp** thực sự xuất hiện; **10 lớp hoàn toàn vắng mặt (`support = 0`)**: `Blipcare Blood Pressure meter`, `IPhone`, `MacBook`, `MacBook/Iphone`, `Nest Dropcam`, `PIX-STAR Photo-frame`, `TP-Link Day Night Cloud camera`, `TP-Link Smart plug`, `Withings Smart Baby Monitor`, và `iHome`.
- **Hệ quả:** Vì `metrics_utils.py` tính trung bình trên đủ 28 nhãn (lớp vắng mặt bị tính F1 = `0.00`), con số Macro F1 cố định giảm từ **89.59%** (18 lớp có mặt) xuống **57.59%** (28 nhãn) đối với Random Forest.

---

### 2.3 Đặc trưng trùng lặp và độ phân giải thời gian
Phiên bản trước dùng 15 đặc trưng, trong đó `pkt_rate` và `byte_rate` đúng bằng `pkt_count` và `byte_count` chia 10 ($r = 1.0$), còn `iat_approx` không đáng tin vì `TIME` chỉ chính xác đến giây. Bản hiện tại bỏ ba đặc trưng này và thêm `active_seconds`, còn **13 đặc trưng**. Top 8: `size_max`, `size_mean`, `byte_count`, `size_min`, `size_std`, `pkt_count`, `has_http_https`, `tcp_ratio`. Hạn chế còn lại: không có thông tin thời gian dưới một giây.

### 2.4 Sự nhầm lẫn giữa các thiết bị cùng hệ sinh thái (Ecosystem Confusion)
Hai thiết bị cùng hãng Belkin vẫn có độ chồng lấn hành vi do dùng chung firmware, UPnP/SSDP (UDP 1900) và gói tin heartbeat định kỳ:
- `Belkin Wemo switch` (RF F1 = `82.77%`, RF Balanced F1 = `83.50%`)
- `Belkin wemo motion sensor` (RF F1 = `77.36%`, RF Balanced F1 = `77.87%`)

### 2.5 Confidence không đồng nghĩa với phát hiện thiết bị lạ
Ứng dụng đánh dấu mẫu có xác suất lớp dự đoán cao nhất dưới ngưỡng 60%. Đây là cảnh báo confidence thấp trên 28 lớp đã biết, chưa phải bộ phát hiện open-set cho thiết bị ngoài tập huấn luyện.

---

### 2.6 Mẫu lặp giữa Train và Test
**89.32%** mẫu Test (77,654/86,935) có bộ 13 đặc trưng trùng với ít nhất một mẫu Train. Tập dữ liệu vẫn chia đúng theo ngày, nên đây không phải lỗi chia dữ liệu; nguyên nhân có thể là thiết bị IoT lặp lại cùng một kiểu lưu lượng. Accuracy (Test) tách theo hai nhóm:

| Mô hình | Mẫu đã gặp trong Train (77,654) | Mẫu mới (9,281) | Toàn bộ Test |
| :--- | :---: | :---: | :---: |
| Random Forest | 98.03% | 90.95% | 97.27% |
| XGBoost | 97.97% | 87.65% | 96.87% |
| MLP (Neural Net) | 97.72% | 86.60% | 96.53% |
| Decision Tree | 97.72% | 82.83% | 96.13% |
| Decision Tree Top 8 (Edge) | 97.77% | 80.45% | 95.93% |

Accuracy chung chủ yếu phản ánh các mẫu lặp lại. Trên mẫu mới, Random Forest giữ điểm tốt nhất (90.95%), còn Decision Tree Top 8 giảm mạnh nhất (80.45%). Hai nhóm có thể khác nhau về tỷ lệ thiết bị, nên chênh lệch không chỉ do việc lặp mẫu. Nguồn: `reports/repeat_analysis.csv` (chạy `analyze_repeats.py`).

---

## ⚖️ 3. Bảng So sánh Đánh đổi Kỹ thuật (Engineering Trade-off Matrix)

| Mô hình / lần chạy | Đặc trưng | Accuracy test | Macro F1 (28 nhãn) | Macro F1 (18 có mặt) | Dung lượng | Độ trễ (CPU host) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decision Tree Full 13, benchmark | 13 | 96.13% | 53.85% | 83.77% | 1.02 MB | 0.35 µs/mẫu |
| **Decision Tree Top 8 (Edge)** | 8 | 95.93% | 55.02% | 85.58% | 1.07 MB | Chưa đo |
| **Random Forest, được chọn** | 13 | 97.27% | 57.59% | 89.59% | 318.76 MB | 12.71 µs/mẫu |
| XGBoost, benchmark | 13 | 96.87% | 57.39% | 89.28% | 7.37 MB | 9.21 µs/mẫu |

*(Lưu ý: `knn_k5.joblib` nặng 225.02 MB và chậm nhất với 478.21 µs/mẫu.)*

## 🎤 4. Kịch bản Trả lời Phản biện trước Hội đồng Giảng viên

### ❓ Câu 1: "Tại sao Accuracy gần 97%, nhưng Macro F1 báo cáo chỉ 57.59%?"
> *"Dạ thưa Thầy/Cô, có hai nguyên nhân: (1) Tập Train 16 ngày gồm **28 lớp**, nhưng trong 2 ngày Test (`16-10-11`, `16-10-12`) có **10 lớp hoàn toàn không phát sinh lưu lượng** (`support = 0`) và bị quy ước F1 = 0% khi lấy trung bình đều trên 28 nhãn; (2) Nếu tính đúng trên **18 lớp thực sự có mặt trong Test**, Random Forest đạt **89.59% Macro F1** và XGBoost đạt **89.28%**."*

### ❓ Bổ sung: "Nhóm chọn mô hình dựa trên tập nào?"
> *"Dạ thưa Thầy/Cô, nhóm chọn bằng Macro F1 trên **Validation** (Random Forest 95.45%, XGBoost 94.90%). Test chỉ dùng để báo cáo. Cấu hình tuning cũng phải thắng cấu hình mặc định trên Validation mới được dùng."*

### ❓ Bổ sung: "Accuracy cao có phải do Test giống Train không?"
> *"Dạ thưa Thầy/Cô, một phần là đúng. 89.32% mẫu Test có bộ đặc trưng trùng với Train, dù nhóm chia theo ngày. Trên 9,281 mẫu mới, Random Forest đạt 90.95%, thấp hơn mức 97.27% của toàn bộ Test. Nhóm báo cáo cả hai con số."*

### ❓ Câu 2: "Tại sao nhóm lại dùng Time-based Split 16 / 2 / 2 ngày?"
> *"Dạ thưa Thầy/Cô, việc chia liên tiếp 16 ngày Train (`23/09–08/10`), 2 ngày Validation (`09–10/10`) và 2 ngày Test (`11–12/10`) mô phỏng đúng bài toán học từ quá khứ và dự đoán tương lai. Đặc biệt, `StandardScaler` chỉ được fit trên 16 ngày Train nên Validation và Test đều độc lập hoàn toàn ở bước tiền xử lý."*

### ❓ Câu 3: "Hệ thống làm thế nào để phát hiện Thiết bị lạ (Rogue / Unknown Device)?"
> *"Dashboard hiện dùng confidence threshold (mặc định 60%) để cảnh báo các dự đoán có độ tự tin thấp trên 28 lớp đã biết. Nhóm chưa thực hiện đánh giá open-set với thiết bị hoàn toàn ngoài danh mục huấn luyện nên xác định rõ đây là hướng phát triển tiếp theo."*

### ❓ Câu 4: "Nếu triển khai trên Router gia đình (OpenWrt / Raspberry Pi) và trên Server, nhóm chọn mô hình nào?"
> *"Trên Edge Router, nhóm đề xuất **Decision Tree Top 8** (1.07 MB, 95.93% Accuracy), có thể giới hạn thêm `max_depth` để thu gọn hơn nữa khi đo thực tế trên thiết bị đích. Trên Server giám sát, **Random Forest** đạt điểm cao nhất (97.27% Acc / 89.59% Macro F1 trên 18 lớp có mặt), còn **XGBoost** cân bằng tối ưu giữa hiệu năng và kích thước gọn nhẹ (**7.37 MB**, 89.28% Macro F1)."*

## 🚀 5. Đề xuất Hướng Phát triển
1. **Đánh giá Rolling-window cho 28 lớp:** Đánh giá qua nhiều cặp ngày Test để đảm bảo đủ mẫu cho cả 10 lớp thiết bị hiếm/ngắt quãng.
2. **Kiểm chứng trên phần cứng Edge:** Đo latency, RAM, CPU và thử cắt giảm `max_depth` cho `edge_decision_tree_top8.joblib`.
3. **Phân loại Phân cấp (Hierarchical Classification):** Tầng 1 phân loại **9 nhóm Category** (đã đạt **98.14% Accuracy / 96.00% Macro F1**), Tầng 2 phân loại chi tiết thiết bị trong nhóm.
4. **Chống tấn công Traffic Padding & hỗ trợ QUIC/HTTP/3.**
