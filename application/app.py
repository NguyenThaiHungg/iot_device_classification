"""
IoT Device Classification & Network Monitor - Flask Application
================================================================
Stage 3: Interactive Demo & Device Classification Preview
Supports:
- Dual Deployment Modes: Edge Router (Decision Tree) vs Server (Random Forest / XGBoost)
- Dynamic metrics loaded from reports/benchmark_results.csv & models/edge_model_metadata.json
- Random sample simulation from the preprocessed UNSW test set
- Known-class device and category predictions
- True labels shown next to predictions, so wrong but confident results are visible
- Low-confidence warnings; no open-set/unknown-device detection
"""

import os
import sys
import json
import math
import time
import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
PREPROCESSED_DIR = os.path.join(BASE_DIR, "data_preprocessed")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

# device_config.py nằm ở thư mục gốc, còn app chạy từ application/
sys.path.insert(0, BASE_DIR)
from device_config import DEVICE_CATEGORY_MAP  # noqa: E402

DEFAULT_MODEL = "edge_top8"
MAX_SAMPLE_SIZE = 200

app = Flask(__name__)

# Tải trước Metadata
print("[*] Đang khởi tạo ứng dụng IoT Monitor...")
with open(os.path.join(PREPROCESSED_DIR, "dataset_metadata.json"), "r", encoding="utf-8") as f:
    metadata = json.load(f)

scaled_cols = metadata["scaled_columns"]
window_seconds = metadata["window_seconds"]
device_classes = metadata["device_classes"]

# Tải metadata của mô hình rút gọn Edge Top 8 nếu có
edge_meta_file = os.path.join(MODELS_DIR, "edge_model_metadata.json")
if os.path.exists(edge_meta_file):
    with open(edge_meta_file, "r", encoding="utf-8") as f:
        edge_metadata = json.load(f)
    edge_scaled_cols = edge_metadata.get("scaled_columns", scaled_cols)
else:
    edge_metadata = {}
    edge_scaled_cols = scaled_cols

# Tải kết quả benchmark động từ CSV để hiển thị đúng số liệu sau khi train lại
benchmark_map = {}
benchmark_csv = os.path.join(REPORTS_DIR, "benchmark_results.csv")
if os.path.exists(benchmark_csv):
    bdf = pd.read_csv(benchmark_csv)
    for _, row in bdf.iterrows():
        benchmark_map[row["Model"]] = row.to_dict()


def _model_size_kb(filename):
    path = os.path.join(MODELS_DIR, filename)
    return os.path.getsize(path) / 1024 if os.path.exists(path) else 0.0


edge_kb = _model_size_kb("edge_decision_tree_top8.joblib")
dt_kb = _model_size_kb("decision_tree.joblib")
dt_row = benchmark_map.get("Decision Tree", {})
rf_row = benchmark_map.get("Random Forest", {})
xgb_row = benchmark_map.get("XGBoost", {})
n_full = len(scaled_cols)


def _scores(accuracy, macro_f1_present):
    """Chuỗi điểm Test; Macro F1 tính trên các lớp có mặt trong tập Test."""
    return f"Test {accuracy:.2f}% Acc / {macro_f1_present:.2f}% Macro F1"


def _load_model(filename):
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        raise SystemExit(
            f"[!] Thiếu {path}. Hãy chạy preprocess.py, evaluate_all.py và "
            "tune_and_prune.py ở thư mục gốc trước khi mở dashboard."
        )
    return joblib.load(path)


# Tải sẵn các mô hình
models = {
    "edge_top8": {
        "name": (
            f"Decision Tree Top {len(edge_scaled_cols)} (Edge — {edge_kb:.1f} KiB, "
            + _scores(edge_metadata.get("test_accuracy", 0), edge_metadata.get("test_macro_f1_present", 0))
            + ")"
        ),
        "type": "edge",
        "model": _load_model("edge_decision_tree_top8.joblib"),
        "latency_us": None,
        "features": edge_scaled_cols,
    },
    "decision_tree": {
        "name": (
            f"Decision Tree Full {n_full} ({dt_kb:.1f} KiB, "
            + _scores(dt_row.get("Accuracy (%)", 0), dt_row.get("Macro F1 Present (%)", 0))
            + ")"
        ),
        "type": "edge",
        "model": _load_model("decision_tree.joblib"),
        "latency_us": dt_row.get("Infer Latency (µs)"),
        "features": scaled_cols,
    },
    "random_forest": {
        "name": (
            "Random Forest (Server — "
            + _scores(rf_row.get("Accuracy (%)", 0), rf_row.get("Macro F1 Present (%)", 0))
            + ")"
        ),
        "type": "server",
        "model": _load_model("random_forest.joblib"),
        "latency_us": rf_row.get("Infer Latency (µs)"),
        "features": scaled_cols,
    },
    "xgboost": {
        "name": (
            "XGBoost (Server — "
            + _scores(xgb_row.get("Accuracy (%)", 0), xgb_row.get("Macro F1 Present (%)", 0))
            + ")"
        ),
        "type": "server",
        "model": _load_model("xgboost.joblib"),
        "latency_us": xgb_row.get("Infer Latency (µs)"),
        "features": scaled_cols,
    },
}

# Tải tập Test để giả lập dữ liệu mạng thực tế
test_df = pd.read_csv(os.path.join(PREPROCESSED_DIR, "test.csv"))

# Gọi thử mỗi mô hình một lần, để độ trễ đo được không gồm chi phí khởi động
for _info in models.values():
    _info["model"].predict_proba(test_df[_info["features"]].head(1).to_numpy())


@app.route("/")
def index():
    model_options = [{"id": k, "name": v["name"]} for k, v in models.items()]
    return render_template(
        "index.html",
        num_classes=len(device_classes),
        model_options=model_options,
    )


@app.route("/api/models", methods=["GET"])
def get_available_models():
    """Trả về danh sách các mô hình khả dụng và thông số"""
    model_list = []
    for k, v in models.items():
        model_list.append({
            "id": k,
            "name": v["name"],
            "type": v["type"],
            "latency_us": v["latency_us"],
        })
    return jsonify(model_list)


def parse_simulation_request(data):
    """Kiểm tra tham số của /api/simulate; ném ValueError kèm thông báo nếu sai."""
    if not isinstance(data, dict):
        raise ValueError("Nội dung gửi lên phải là một JSON object.")

    model_id = data.get("model_id", DEFAULT_MODEL)
    if not isinstance(model_id, str) or model_id not in models:
        raise ValueError(f"model_id không hợp lệ. Các giá trị cho phép: {', '.join(models)}.")

    sample_size = data.get("sample_size", 40)
    if type(sample_size) is not int or not 1 <= sample_size <= MAX_SAMPLE_SIZE:
        raise ValueError(f"sample_size phải là số nguyên từ 1 đến {MAX_SAMPLE_SIZE}.")

    threshold = data.get("threshold", 0.60)
    if type(threshold) not in (int, float) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold phải là số từ 0 đến 1.")

    return model_id, sample_size, float(threshold)


@app.route("/api/simulate", methods=["POST"])
def simulate_traffic():
    """Lấy mẫu ngẫu nhiên từ tập Test và phân loại bằng mô hình đã chọn."""
    try:
        model_key, sample_size, confidence_threshold = parse_simulation_request(
            request.get_json(silent=True)
        )
    except ValueError as err:
        return jsonify({"status": "error", "message": str(err)}), 400

    selected_model_info = models[model_key]
    model = selected_model_info["model"]

    sample_rows = test_df.sample(n=min(sample_size, len(test_df)))
    X_input = sample_rows[selected_model_info["features"]].to_numpy()

    # Một lần predict_proba cho cả nhãn lẫn độ tin cậy; chỉ đo thời gian của mô hình
    t0 = time.perf_counter()
    probas = model.predict_proba(X_input)
    infer_time_ms = (time.perf_counter() - t0) * 1000

    best = probas.argmax(axis=1)
    predictions = model.classes_[best]
    confidences = probas[np.arange(len(best)), best]

    results = []
    category_counts = {}
    for i, row in enumerate(sample_rows.to_dict("records")):
        device = device_classes[predictions[i]]
        category = DEVICE_CATEGORY_MAP.get(device, "Other")
        confidence = float(confidences[i])
        category_counts[category] = category_counts.get(category, 0) + 1
        results.append({
            "id": i + 1,
            "device": device,
            "actual": row["device"],
            "is_correct": device == row["device"],
            "category": category,
            "confidence": round(confidence * 100, 1),
            "is_low_confidence": confidence < confidence_threshold,
            "pkt_rate": round(row["raw_pkt_count"] / window_seconds, 1),
            "byte_rate": round(row["raw_byte_count"] / window_seconds, 1),
            "tcp_ratio": round(row["raw_tcp_ratio"] * 100, 1),
            "has_dns": bool(row["raw_has_dns"]),
        })

    return jsonify({
        "status": "success",
        "model_used": selected_model_info["name"],
        "model_type": selected_model_info["type"],
        "infer_time_ms": round(infer_time_ms, 2),
        "avg_latency_us": round(infer_time_ms / len(results) * 1000, 2),
        "total_samples": len(results),
        "correct_samples": sum(r["is_correct"] for r in results),
        "unique_devices": len({r["device"] for r in results if not r["is_low_confidence"]}),
        "low_confidence_alerts": sum(r["is_low_confidence"] for r in results),
        "category_counts": category_counts,
        "devices": results,
    })


if __name__ == "__main__":
    print("[*] Máy chủ IoT Dashboard sẵn sàng tại: http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)