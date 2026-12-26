"""Đo điểm trên mẫu Test có / không có bộ đặc trưng trùng với một mẫu Train.

Chạy sau evaluate_all.py và tune_and_prune.py. Kết quả: reports/repeat_analysis.csv
"""
import json
import os

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data_preprocessed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_PATH = os.path.join(BASE_DIR, "reports", "repeat_analysis.csv")

MODELS = {
    "Random Forest": "random_forest.joblib",
    "XGBoost": "xgboost.joblib",
    "MLP (Neural Net)": "mlp_neural_net.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Decision Tree Top 8 (Edge)": "edge_decision_tree_top8.joblib",
}


def seen_in_train(train_features, test_features):
    """Đánh dấu dòng Test có toàn bộ đặc trưng trùng với ít nhất một dòng Train."""
    train_hashes = pd.util.hash_pandas_object(train_features.round(6), index=False)
    test_hashes = pd.util.hash_pandas_object(test_features.round(6), index=False)
    return test_hashes.isin(set(train_hashes)).to_numpy()


def main():
    with open(os.path.join(DATA_DIR, "dataset_metadata.json"), encoding="utf-8") as f:
        columns = json.load(f)["scaled_columns"]
    with open(os.path.join(MODEL_DIR, "edge_model_metadata.json"), encoding="utf-8") as f:
        edge_columns = json.load(f)["scaled_columns"]

    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"), usecols=columns)[columns]
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"), usecols=columns + ["device_label"])
    y_test = test["device_label"].to_numpy()
    seen = seen_in_train(train, test[columns])
    print(f"Mẫu Test trùng đặc trưng với Train: {seen.sum():,}/{len(seen):,} ({seen.mean() * 100:.2f}%)")

    rows = []
    for name, filename in MODELS.items():
        used = edge_columns if "Edge" in name else columns
        model = joblib.load(os.path.join(MODEL_DIR, filename))
        y_pred = model.predict(test[used].to_numpy())
        rows.append({
            "Model": name,
            "Seen Samples": int(seen.sum()),
            "Seen Accuracy (%)": round(accuracy_score(y_test[seen], y_pred[seen]) * 100, 2),
            "Unseen Samples": int((~seen).sum()),
            "Unseen Accuracy (%)": round(accuracy_score(y_test[~seen], y_pred[~seen]) * 100, 2),
            "Overall Accuracy (%)": round(accuracy_score(y_test, y_pred) * 100, 2),
        })
    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT_PATH, index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
