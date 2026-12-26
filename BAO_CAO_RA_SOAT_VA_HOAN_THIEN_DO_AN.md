# BÁO CÁO RÀ SOÁT TOÀN DIỆN VÀ HOÀN THIỆN ĐỒ ÁN
## Đề tài: Phân loại Thiết bị IoT trong mạng Smart Home bằng Machine Learning
**Môn học:** NT120 — Nhập môn Trí tuệ Nhân tạo cho Mạng máy tính và An toàn thông tin  
**Lớp:** NT120.R12 | **Đại học Công nghệ Thông tin (VNUHCM-UIT)**  
**Cập nhật rà soát:** 26/12/2026 (sau khi sửa pipeline và train lại toàn bộ 20 ngày)

---

> Toàn bộ CSV trong `reports/` và các báo cáo Markdown chính đã được đồng bộ theo đợt huấn luyện **20 ngày Time-based Split (16 / 2 / 2 ngày, 28 nhãn thiết bị cố định)**.

## 1. Tóm tắt Kết quả Rà soát (Executive Summary)

Đồ án thực hiện **Đề tài số #18** (*IoT Device Identification from Network Traffic*):
- **Dữ liệu & Phân chia 20 ngày:**
  - **Train (16 ngày: `16-09-23` → `16-10-08`):** `983,108` mẫu (`13,544,056` gói tin). `StandardScaler` và `LabelEncoder` **chỉ fit trên tập Train**.
  - **Validation (2 ngày: `16-10-09`, `16-10-10`):** `103,388` mẫu (`901,179` gói tin).
  - **Test cuối (2 ngày: `16-10-11`, `16-10-12`):** `86,935` mẫu (`6,615,819` gói tin).
- **Không gian nhãn:** **28 nhãn thiết bị** (`18` lớp có mặt trong Test, `10` lớp `support = 0`) và **9 nhóm Category** (cả `9` nhóm đều có mặt trong Test).
- **Chiến lược triển khai kép (Dual-Deployment):**
  - **Edge:** `Decision Tree Top 8` (`1.07 MB` / `1,095.8 KiB`), Test cuối **95.93% Accuracy / 55.02% Macro F1 (28 nhãn)**.
  - **Server:** `Random Forest (Default)` dẫn đầu (**97.27% Acc / 57.59% Macro F1 28 nhãn / 89.59% trên 18 lớp có mặt**, `318.76 MB`); `XGBoost (Default)` gọn nhẹ (**7.37 MB**, **96.87% / 57.39% / 89.28%**).
- **Ứng dụng demo:** Dashboard **IoT Sentinel Guard** (`application/app.py`, `templates/index.html`) đã chuyển sang đọc động số lớp (`28`) và metric từ JSON/CSV.

---

## 2. Bảng Đối chiếu 13 Mục Tiêu chuẩn theo Đề cương NT120

| STT | Mục trong Đề cương | Trạng thái kỹ thuật | Vị trí lưu trữ & Đánh giá |
| :---: | :--- | :---: | :--- |
| **1** | **Giới thiệu & Phát biểu bài toán** | ✅ Hoàn thiện | `GIAI_DOAN_1...md`, `README.md` |
| **2** | **Khảo sát giải pháp liên quan** | ✅ Hoàn thiện | So sánh DPI vs Traffic Fingerprinting (Metadata-only) |
| **3** | **Thiết lập môi trường & Nạp dữ liệu** | ✅ Hoàn thiện | `requirements.txt`, đủ 20 ngày CSV, `List_Of_Devices.txt` |
| **4** | **Tiền xử lý & Trích xuất đặc trưng** | ✅ Hoàn thiện | `preprocess.py`: cửa sổ 10s, 13 đặc trưng, split 16/2/2 không leakage |
| **5** | **Phương pháp tiếp cận** | ✅ Hoàn thiện | 2 Baselines (Dummy, Logistic Regression) + 5 mô hình ML |
| **6** | **Thực nghiệm & Đánh giá kết quả** | ✅ Hoàn thiện | `evaluate_all.py`, `tune_and_prune.py`, `experiment_imbalance.py` |
| **7** | **Phân tích và Thảo luận** | ✅ Hoàn thiện | `GIAI_DOAN_2...md`, `DANH_GIA_CHAT_LUONG_MO_HINH.md` |
| **8** | **Kết luận & Hướng phát triển** | ✅ Hoàn thiện | `GIAI_DOAN_3...md` |
| **9** | **Đóng góp của thành viên** | ✅ Hoàn thiện | Nhóm 2 thành viên theo xác nhận giảng viên |
| **10**| **Tài liệu tham khảo** | ✅ Hoàn thiện | UNSW IEEE TMC 2019, scikit-learn, XGBoost |
| **11**| **Phụ lục: Ứng dụng thực tế** | ✅ Hoàn thiện | `application/` (Flask API động + Dashboard Chart.js) |
| **12**| **Checklist trước khi nộp** | ⚠️ Còn việc | Chạy lại test dashboard, cập nhật notebook `course/*.ipynb` & slide |
| **13**| **Chuẩn bị Thuyết trình** | ⚠️ Cần đồng bộ | Cập nhật số liệu 20 ngày / 28 lớp vào `slides/` |

---

## 3. Cập nhật sau đợt huấn luyện 20 ngày

### 3.1 Kết quả Feature Pruning & Tuning (cập nhật 26/12/2026)
- **Validation (Macro F1, 16 lớp có mặt):** `Decision Tree Top 8` đạt **97.52% Accuracy / 94.25%**; `Random Forest Top 8` đạt **97.83% / 95.71%**.
- **Test cuối:** `Random Forest Full 13 (mặc định)` **97.27% / 89.59%**; `Decision Tree Full 13 (tuning)` **96.12% / 83.73%**; `Decision Tree Top 8 Edge` **95.93% / 85.58%** (Accuracy / Macro F1 18 lớp có mặt).
- **Top 8 đặc trưng:** `size_max`, `size_mean`, `byte_count`, `size_min`, `size_std`, `pkt_count`, `has_http_https`, `tcp_ratio`.
- **Thay đổi phương pháp:** bỏ đặc trưng trùng lặp (15 → 13), tính gói nội bộ cho cả hai thiết bị, chọn mô hình bằng Validation, thêm test tự động.
- **Dọn dẹp artifact cũ:** Đã xóa `models/random_forest_tuned_fit_23_24.joblib` và `models/decision_tree_tuned_fit_23_24.joblib`; đã thêm 4 file model `>100 MB` vào `.gitignore`.

### 3.2 Giao diện Dashboard & Tài liệu
- `application/app.py` và `application/templates/index.html` đọc động metadata/CSV, không còn hardcode 21 lớp hay thông số cũ.
- `README.md`, `GIAI_DOAN_1...md`, `GIAI_DOAN_2...md`, `GIAI_DOAN_3...md`, `DANH_GIA_CHAT_LUONG_MO_HINH.md`, và `reports/MACRO_F1_21_CLASS_NOTE.md` đã được cập nhật đồng bộ theo kết quả 20 ngày.

---

## 4. Các Việc Còn Lại Trước Khi Nộp Bài

1. **Kiểm tra chạy thử Dashboard:** Chạy `cd application && python app.py`, xác nhận dropdown hiển thị đúng **28 lớp thiết bị** và số liệu mới.
2. **Đồng bộ Notebook & Slide:** Cập nhật số liệu/text trong `course/NT120_DoAn_Nhom22_PhanLoaiThietBiIoT.ipynb` và `slides/` nếu nộp kèm trong bộ báo cáo.
3. **Thuyết minh rõ 28 nhãn vs 18 lớp có mặt:** Nêu rõ 10 lớp có `support = 0` trong 2 ngày Test `16-10-11`, `16-10-12` khiến Macro F1 cố định 28 nhãn là `57.59%` trong khi Macro F1 trên 18 lớp thực tế có mặt là `89.59%` (Random Forest).
