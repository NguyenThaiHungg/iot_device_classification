"""
Evaluate All Models - Stage 2: Machine Learning Model Training & Benchmark
==========================================================================
Topic: IoT Device Classification (NT120)
Dataset: UNSW Smart Home IoT Traffic Dataset
Strategy: Time-Based Split Evaluation
- Fit trên Train, chọn mô hình tốt nhất bằng Macro F1 trên Validation.
- Test chỉ dùng để báo cáo, không tham gia chọn mô hình.

Models:
- Baseline 0: DummyClassifier (Majority Class / Floor Metric)
- Baseline 1: Logistic Regression (Multinomial Linear ML Baseline)
- Model 2   : Decision Tree (CART)
- Model 3   : Random Forest (Bagging Ensemble - Recommended)
- Model 4   : XGBoost (Gradient Boosting)
- Model 5   : K-Nearest Neighbors (KNN)
- Model 6   : Multilayer Perceptron (MLP - Neural Network)

Outputs:
- reports/benchmark_results.csv
- reports/per_class_results.csv
- reports/figures/confusion_matrix_best.png
- reports/figures/feature_importance.png
- reports/figures/model_comparison.png
- models/best_model.joblib
"""

import os
import time
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from metrics_utils import macro_f1_score_fixed_labels, macro_f1_score_present_labels

# ==================== CẤU HÌNH ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PREPROCESSED_DIR = os.path.join(BASE_DIR, "data_preprocessed")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

RANDOM_STATE = 42
TARGET_TASK = "device_label"  # "device_label" (28 classes) hoặc "category_label" (9 classes)


def load_data():
    """Nạp dữ liệu train, val, test và metadata từ data_preprocessed/"""
    print("[*] Đang tải tập Train, Validation và Test...")
    with open(os.path.join(PREPROCESSED_DIR, "dataset_metadata.json"), "r", encoding="utf-8") as f:
        metadata = json.load(f)

    scaled_cols = metadata["scaled_columns"]
    classes = metadata["device_classes"] if TARGET_TASK == "device_label" else metadata["category_classes"]

    splits = {}
    for split in ("train", "val", "test"):
        df = pd.read_csv(
            os.path.join(PREPROCESSED_DIR, f"{split}.csv"),
            usecols=scaled_cols + [TARGET_TASK],
        )
        splits[split] = (df[scaled_cols].to_numpy(), df[TARGET_TASK].to_numpy())
        print(f"    -> {split:5s}: X={splits[split][0].shape}")
    print(f"    -> Số lớp mục tiêu: {len(classes)} ({TARGET_TASK})")

    return splits, metadata["feature_columns"], classes


def get_models():
    """Khởi tạo danh sách các mô hình từ Baseline đến nâng cao"""
    models = {
        # 1. Mốc sàn tối thiểu (Trivial Baseline)
        "Dummy (Majority)": DummyClassifier(strategy="most_frequent"),

        # 2. Đường cơ sở học máy tuyến tính (Linear ML Baseline)
        "Logistic Regression": LogisticRegression(
            max_iter=300, 
            solver="lbfgs", 
            random_state=RANDOM_STATE
        ),

        # 3. Cây quyết định đơn lẻ (Single Tree)
        "Decision Tree": DecisionTreeClassifier(
            max_depth=15, 
            min_samples_split=10, 
            random_state=RANDOM_STATE
        ),

        # 4. Rừng ngẫu nhiên (Ensemble Bagging)
        "Random Forest": RandomForestClassifier(
            n_estimators=100, 
            max_depth=20, 
            random_state=RANDOM_STATE, 
            n_jobs=-1
        ),

        # 5. XGBoost (Ensemble Gradient Boosting)
        "XGBoost": XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=6,
            tree_method="hist",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            eval_metric="mlogloss"
        ),

        # 6. K-Nearest Neighbors (Instance-based)
        "KNN (k=5)": KNeighborsClassifier(
            n_neighbors=5,
            metric="euclidean",
            algorithm="kd_tree",
            n_jobs=-1
        ),

        # 7. Multilayer Perceptron (Neural Network)
        "MLP (Neural Net)": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            activation="relu",
            max_iter=40,
            early_stopping=True,
            random_state=RANDOM_STATE
        )
    }
    return models


def evaluate_model(name, model, splits, n_classes):
    """Huấn luyện trên Train; đo Macro F1 trên Validation và toàn bộ chỉ số trên Test."""
    print(f"\n[{name}] Bắt đầu huấn luyện...")
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]
    class_ids = np.arange(n_classes)

    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0

    val_pred = model.predict(X_val)

    # Đo thời gian suy diễn (Inference latency) theo lô trên toàn bộ Test
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    inf_latency_us = (time.perf_counter() - t0) / len(X_test) * 1_000_000

    def pct(value):
        return round(value * 100, 2)

    metrics = {
        "Model": name,
        "Accuracy (%)": pct(accuracy_score(y_test, y_pred)),
        "Balanced Acc (%)": pct(balanced_accuracy_score(y_test, y_pred)),
        "Macro Precision (%)": pct(precision_score(y_test, y_pred, labels=class_ids, average="macro", zero_division=0)),
        "Macro Recall (%)": pct(recall_score(y_test, y_pred, labels=class_ids, average="macro", zero_division=0)),
        "Macro F1 (%)": pct(macro_f1_score_fixed_labels(y_test, y_pred, class_ids)),
        "Macro F1 Present (%)": pct(macro_f1_score_present_labels(y_test, y_pred)),
        "Weighted F1 (%)": pct(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "Val Accuracy (%)": pct(accuracy_score(y_val, val_pred)),
        "Val Macro F1 Present (%)": pct(macro_f1_score_present_labels(y_val, val_pred)),
        "Train Time (s)": round(train_time, 2),
        "Infer Latency (µs)": round(inf_latency_us, 2),
    }
    print(f"    -> Train {train_time:.2f}s | Infer {inf_latency_us:.2f} µs/mẫu")
    print(f"    -> Val  Macro F1 (lớp có mặt): {metrics['Val Macro F1 Present (%)']:.2f}%")
    print(f"    -> Test Accuracy {metrics['Accuracy (%)']:.2f}% | Macro F1 {metrics['Macro F1 (%)']:.2f}% "
          f"({n_classes} nhãn) / {metrics['Macro F1 Present (%)']:.2f}% (lớp có mặt)")
    return metrics, y_pred


def build_per_class_table(y_train, y_true, y_pred, classes):
    """Bảng kết quả từng lớp trên Test, kèm lớp bị nhầm sang nhiều nhất."""
    class_ids = np.arange(len(classes))
    cm = confusion_matrix(y_true, y_pred, labels=class_ids)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, zero_division=0
    )
    rows = []
    for i, device in enumerate(classes):
        present = support[i] > 0
        errors = cm[i].copy()
        errors[i] = 0
        rows.append({
            "Device": device,
            "Train Samples": int((y_train == i).sum()),
            "Test Samples": int(support[i]),
            # Lớp không có mẫu Test thì không có điểm, để trống thay vì ghi 0
            "Precision (%)": round(precision[i] * 100, 2) if present else np.nan,
            "Recall (%)": round(recall[i] * 100, 2) if present else np.nan,
            "F1 (%)": round(f1[i] * 100, 2) if present else np.nan,
            "Top Confusion": classes[errors.argmax()] if errors.sum() else "",
            "Top Confusion Samples": int(errors.max()),
            "False Positives": int(cm[:, i].sum() - cm[i, i]),
        })
    return pd.DataFrame(rows).sort_values("F1 (%)", na_position="last")


def plot_model_comparison(results_df):
    """Vẽ biểu đồ so sánh Accuracy và hai cách tính Macro F1 giữa các mô hình"""
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(results_df))
    width = 0.27
    series = [
        ("Accuracy (%)", "Accuracy", "#2b5c8f"),
        ("Macro F1 Present (%)", "Macro F1 (lớp có mặt trong Test)", "#3f9c7a"),
        ("Macro F1 (%)", "Macro F1 (toàn bộ nhãn)", "#e27c38"),
    ]
    for k, (column, label, color) in enumerate(series):
        bars = ax.bar(x + (k - 1) * width, results_df[column], width, label=label, color=color)
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)

    ax.set_ylabel("Điểm phần trăm (%)", fontsize=12)
    ax.set_title("So sánh Hiệu năng các Mô hình (Time-based Test Set)", fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["Model"], rotation=15, ha="right", fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim(0, 110)
    ax.grid(axis="y", linestyle="--", alpha=0.7)

    plt.tight_layout()
    chart_path = os.path.join(FIGURES_DIR, "model_comparison.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"[*] Đã lưu biểu đồ so sánh mô hình: {chart_path}")


def plot_feature_importance(model, feature_names):
    """Vẽ biểu đồ độ quan trọng đặc trưng (Feature Importance) từ Random Forest"""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        sorted_names = [feature_names[i] for i in indices]
        sorted_vals = importances[indices]

        plt.figure(figsize=(10, 6))
        colors = sns.color_palette("viridis", len(sorted_names))
        sns.barplot(x=sorted_vals, y=sorted_names, hue=sorted_names, palette=colors, legend=False)
        plt.title("Độ quan trọng của các Đặc trưng (Feature Importance - Random Forest)", fontsize=13, fontweight="bold")
        plt.xlabel("Mức độ quan trọng tương đối", fontsize=11)
        plt.ylabel("Đặc trưng lưu lượng (10s Window)", fontsize=11)
        plt.grid(axis="x", linestyle="--", alpha=0.7)
        plt.tight_layout()

        chart_path = os.path.join(FIGURES_DIR, "feature_importance.png")
        plt.savefig(chart_path, dpi=300)
        plt.close()
        print(f"[*] Đã lưu biểu đồ Feature Importance: {chart_path}")


def plot_confusion_matrix_heatmap(y_true, y_pred, classes, model_name):
    """Vẽ Heatmap Ma trận nhầm lẫn chuẩn hóa cho mô hình tốt nhất"""
    unique_labels = sorted(list(set(y_true) | set(y_pred)))
    target_names = [classes[i] if i < len(classes) else str(i) for i in unique_labels]

    cm = confusion_matrix(y_true, y_pred, labels=unique_labels, normalize="true")

    plt.figure(figsize=(14, 11))
    sns.heatmap(
        cm, 
        annot=True, 
        fmt=".2f", 
        cmap="Blues", 
        xticklabels=target_names, 
        yticklabels=target_names,
        cbar_kws={"label": "Tỷ lệ chuẩn hóa (Recall)"}
    )
    plt.title(f"Normalized Confusion Matrix — {model_name} (Time-Based Test)", fontsize=14, fontweight="bold")
    plt.xlabel("Nhãn Dự đoán (Predicted Device)", fontsize=12)
    plt.ylabel("Nhãn Thực tế (Actual Device)", fontsize=12)
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.yticks(fontsize=9)
    plt.tight_layout()

    chart_path = os.path.join(FIGURES_DIR, "confusion_matrix_best.png")
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"[*] Đã lưu biểu đồ Confusion Matrix: {chart_path}")


def main():
    print("=" * 70)
    print("GIAI ĐOẠN 2: HUẤN LUYỆN, ĐÁNH GIÁ & SO SÁNH CÁC MÔ HÌNH MACHINE LEARNING")
    print("=" * 70)
    start_all = time.time()

    # 1. Nạp dữ liệu
    splits, raw_feature_cols, classes = load_data()
    y_train, y_test = splits["train"][1], splits["test"][1]

    # 2. Huấn luyện và đánh giá từng mô hình
    results, trained_models, preds = [], {}, {}
    for name, model in get_models().items():
        metrics, preds[name] = evaluate_model(name, model, splits, len(classes))
        results.append(metrics)
        trained_models[name] = model

    results_df = pd.DataFrame(results)
    csv_results_path = os.path.join(REPORTS_DIR, "benchmark_results.csv")
    results_df.to_csv(csv_results_path, index=False)
    print(f"\n[*] Đã lưu bảng tổng kết số liệu vào: {csv_results_path}")
    print(results_df.to_string(index=False))

    # 3. Chọn mô hình tốt nhất bằng Validation (không nhìn vào Test)
    candidates = results_df[results_df["Model"] != "Dummy (Majority)"]
    best_row = candidates.loc[candidates["Val Macro F1 Present (%)"].idxmax()]
    best_model_name = best_row["Model"]
    print(f"\n[*] MÔ HÌNH ĐƯỢC CHỌN (theo Validation): {best_model_name} "
          f"(Val Macro F1 = {best_row['Val Macro F1 Present (%)']}%, "
          f"Test Macro F1 = {best_row['Macro F1 Present (%)']}% trên lớp có mặt)")

    # 4. Lưu toàn bộ mô hình và mô hình được chọn
    for model_name, mdl in trained_models.items():
        slug = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
        joblib.dump(mdl, os.path.join(MODELS_DIR, f"{slug}.joblib"))
    joblib.dump(trained_models[best_model_name], os.path.join(MODELS_DIR, "best_model.joblib"))
    print(f"[*] Đã lưu toàn bộ {len(trained_models)} mô hình vào: {MODELS_DIR}")

    # 5. Trực quan hóa
    plot_model_comparison(results_df)
    plot_feature_importance(trained_models["Random Forest"], raw_feature_cols)
    plot_confusion_matrix_heatmap(y_test, preds[best_model_name], classes, best_model_name)

    # 6. Báo cáo chi tiết theo từng lớp của mô hình được chọn
    per_class_df = build_per_class_table(y_train, y_test, preds[best_model_name], classes)
    per_class_df.to_csv(os.path.join(REPORTS_DIR, "per_class_results.csv"), index=False)
    print(f"\nKẾT QUẢ TỪNG LỚP TRÊN TEST — {best_model_name}")
    print(per_class_df.to_string(index=False))

    total_time = time.time() - start_all
    print("=" * 70)
    print(f"HOÀN THÀNH GIAI ĐOẠN 2 THÀNH CÔNG TRONG {total_time:.2f} GIÂY!")
    print("=" * 70)


if __name__ == "__main__":
    main()
