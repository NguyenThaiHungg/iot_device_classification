"""
Stage 3.1: Time-aware hyperparameter tuning and feature pruning (20-day split).

Protocol:
- Read train.csv, val.csv, test.csv and dataset_metadata.json dynamically.
- Search hyperparameters with a lightweight expanding-window CV on the last 4 train days.
- Compare the tuned configuration with the benchmark default on val.csv and keep
  the better one, so tuning can never replace a stronger default.
- Rank features using the selected Random Forest fitted on the full training set.
- Compare Full / Top 8 / Top 5 feature sets on val.csv (never on test.csv).
- Evaluate the final models once on test.csv.
"""

import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import accuracy_score, make_scorer
from metrics_utils import macro_f1_score_fixed_labels, macro_f1_score_present_labels


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PREPROCESSED_DIR = os.path.join(BASE_DIR, "data_preprocessed")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
FIGURES_DIR = os.path.join(REPORTS_DIR, "figures")
MODELS_DIR = os.path.join(BASE_DIR, "models")

RANDOM_STATE = 42
CV_TAIL_DAYS = 4  # Chỉ dùng tối đa 4 ngày cuối tập Train cho CV để tránh fit quá lâu


# Cấu hình mặc định, trùng với evaluate_all.py
DEFAULT_RF_PARAMS = {"n_estimators": 100, "max_depth": 20}
DEFAULT_DT_PARAMS = {"max_depth": 15, "min_samples_split": 10}


class ForwardDaySplit:
    """Expanding-window splitter that never trains on a later day."""

    def __init__(self, day_order):
        self.day_order = list(day_order)

    def get_n_splits(self, X=None, y=None, groups=None):
        return max(0, len(self.day_order) - 1)

    def split(self, X, y=None, groups=None):
        if groups is None:
            raise ValueError("ForwardDaySplit requires source_file groups.")

        groups = np.asarray(groups)
        for split_index in range(1, len(self.day_order)):
            train_days = self.day_order[:split_index]
            validation_day = self.day_order[split_index]

            train_indices = np.flatnonzero(np.isin(groups, train_days))
            validation_indices = np.flatnonzero(groups == validation_day)

            if len(train_indices) == 0 or len(validation_indices) == 0:
                raise ValueError(
                    f"Empty chronological fold: train={train_days}, "
                    f"validation={validation_day}."
                )
            yield train_indices, validation_indices


def score_model(model, X, y_true, labels):
    """Return held-out classification metrics as percentages."""
    predictions = model.predict(X)
    return {
        "Accuracy (%)": round(accuracy_score(y_true, predictions) * 100, 2),
        "Macro F1 (%)": round(
            macro_f1_score_fixed_labels(y_true, predictions, labels) * 100,
            2,
        ),
        "Macro F1 Present (%)": round(
            macro_f1_score_present_labels(y_true, predictions) * 100, 2
        ),
    }


def run_random_search(name, estimator, parameter_space, X, y, groups, cv_days, labels):
    """Search chronologically over cv_days."""
    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=parameter_space,
        n_iter=8,
        scoring=make_scorer(macro_f1_score_fixed_labels, labels=labels),
        cv=ForwardDaySplit(cv_days),
        random_state=RANDOM_STATE,
        n_jobs=1,
        refit=False,
        verbose=1,
        return_train_score=False,
    )
    search.fit(X, y, groups=groups)
    print(f"[*] {name}: best CV Macro F1 = {search.best_score_ * 100:.2f}%")
    print(f"    Best parameters: {search.best_params_}")

    cv_results = pd.DataFrame(search.cv_results_)
    cv_results.insert(0, "Model", name)
    return search, cv_results


def make_model(kind, params):
    if kind == "Random Forest":
        return RandomForestClassifier(**params, random_state=RANDOM_STATE, n_jobs=-1)
    return DecisionTreeClassifier(**params, random_state=RANDOM_STATE)


def select_on_validation(kind, search, default_params, X, y, X_val, y_val, labels):
    """Fit default and tuned configurations on train; keep the better one on validation."""
    rows, best = [], None
    for config, params in (("Default", default_params), ("Tuned", search.best_params_)):
        model = make_model(kind, params)
        start = time.perf_counter()
        model.fit(X, y)
        fit_seconds = time.perf_counter() - start
        metrics = score_model(model, X_val, y_val, labels)
        rows.append(
            {
                "Model": kind,
                "Configuration": config,
                "CV Macro F1 (%)": round(search.best_score_ * 100, 2) if config == "Tuned" else np.nan,
                **{f"Validation {key}": value for key, value in metrics.items()},
                "Fit Time (s)": round(fit_seconds, 3),
                "Parameters": json.dumps(params, ensure_ascii=False),
            }
        )
        print(f"[*] {kind} {config}: val Macro F1 (present) = {metrics['Macro F1 Present (%)']:.2f}%")
        # Hòa điểm thì giữ cấu hình mặc định (đơn giản hơn)
        if best is None or metrics["Macro F1 Present (%)"] > best["metrics"]["Macro F1 Present (%)"]:
            best = {
                "config": config,
                "params": params,
                "model": model,
                "metrics": metrics,
                "fit_seconds": fit_seconds,
            }
    for row in rows:
        row["Selected"] = row["Configuration"] == best["config"]
    return best, rows


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)

    print("=" * 72)
    print("TIME-AWARE HYPERPARAMETER TUNING & FEATURE PRUNING")
    print("=" * 72)

    train_path = os.path.join(PREPROCESSED_DIR, "train.csv")
    val_path = os.path.join(PREPROCESSED_DIR, "val.csv")
    test_path = os.path.join(PREPROCESSED_DIR, "test.csv")
    meta_path = os.path.join(PREPROCESSED_DIR, "dataset_metadata.json")

    if not os.path.exists(val_path):
        raise FileNotFoundError(
            "Không tìm thấy val.csv. Hãy chạy preprocess.py bản 20 ngày trước."
        )

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    if "source_file" not in train_df.columns:
        raise ValueError(
            "train.csv is missing source_file. Run the updated preprocess.py first."
        )

    scaled_cols = metadata["scaled_columns"]
    raw_feature_cols = metadata["feature_columns"]
    device_labels = np.arange(len(metadata["device_classes"]))
    train_files = metadata["train_files"]
    val_files = metadata.get("val_files", [])
    test_files = metadata.get("test_files", [])

    cv_days = train_files[-CV_TAIL_DAYS:] if len(train_files) >= 2 else train_files
    cv_df = train_df[train_df["source_file"].isin(cv_days)].copy()

    print(f"Train days ({len(train_files)}): {len(train_df):,} windows")
    print(f"CV search days ({len(cv_days)}): {cv_days} -> {len(cv_df):,} windows")
    print(f"Validation days ({len(val_files)}): {val_files} -> {len(val_df):,} windows")
    print(f"Final test days ({len(test_files)}): {test_files} -> {len(test_df):,} windows")

    X_cv = cv_df[scaled_cols].to_numpy()
    y_cv = cv_df["device_label"].to_numpy()
    cv_groups = cv_df["source_file"].to_numpy()

    X_all = train_df[scaled_cols].to_numpy()
    y_all = train_df["device_label"].to_numpy()
    X_val = val_df[scaled_cols].to_numpy()
    y_val = val_df["device_label"].to_numpy()
    X_test_full = test_df[scaled_cols].to_numpy()
    y_test = test_df["device_label"].to_numpy()

    rf_parameters = {
        "n_estimators": [100, 150, 200],
        "max_depth": [15, 20, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.8],
        "class_weight": [None, "balanced_subsample"],
    }
    dt_parameters = {
        "max_depth": [8, 12, 15, 20, None],
        "min_samples_split": [2, 5, 10, 20],
        "min_samples_leaf": [1, 2, 5, 10],
        "max_features": [None, "sqrt", 0.8],
        "class_weight": [None, "balanced"],
        "criterion": ["gini", "entropy"],
    }

    rf_search, rf_cv_results = run_random_search(
        "Random Forest",
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        rf_parameters,
        X_cv,
        y_cv,
        cv_groups,
        cv_days,
        device_labels,
    )
    dt_search, dt_cv_results = run_random_search(
        "Decision Tree",
        DecisionTreeClassifier(random_state=RANDOM_STATE),
        dt_parameters,
        X_cv,
        y_cv,
        cv_groups,
        cv_days,
        device_labels,
    )

    cv_results_path = os.path.join(REPORTS_DIR, "hyperparameter_search_cv_results.csv")
    pd.concat([rf_cv_results, dt_cv_results], ignore_index=True).to_csv(
        cv_results_path, index=False
    )

    # Choose between default and tuned configurations on validation
    rf_best, rf_rows = select_on_validation(
        "Random Forest", rf_search, DEFAULT_RF_PARAMS, X_all, y_all, X_val, y_val, device_labels
    )
    dt_best, dt_rows = select_on_validation(
        "Decision Tree", dt_search, DEFAULT_DT_PARAMS, X_all, y_all, X_val, y_val, device_labels
    )
    final_rf, final_dt = rf_best["model"], dt_best["model"]
    pd.DataFrame(rf_rows + dt_rows).to_csv(
        os.path.join(REPORTS_DIR, "hyperparameter_tuning_validation_results.csv"),
        index=False,
    )

    # Rank features using the selected Random Forest fitted on the full training set
    importances = final_rf.feature_importances_
    ranked_indices = np.argsort(importances)[::-1]

    importance_df = pd.DataFrame(
        {
            "Feature": [raw_feature_cols[i] for i in ranked_indices],
            "Importance": [float(importances[i]) for i in ranked_indices],
        }
    )
    importance_df.to_csv(
        os.path.join(REPORTS_DIR, "feature_importance_train.csv"),
        index=False,
    )

    print("\n[*] Feature importance from full training set:")
    for rank, idx in enumerate(ranked_indices, start=1):
        print(f"    {rank:2d}. {raw_feature_cols[idx]:20s} ({importances[idx]:.4f})")

    full_name = f"Full {len(scaled_cols)} Features"
    feature_sets = {
        full_name: list(scaled_cols),
        "Top 8 Features": [scaled_cols[i] for i in ranked_indices[:8]],
        "Top 5 Minimal Features": [scaled_cols[i] for i in ranked_indices[:5]],
    }

    pruning_rows = []
    print("\n[*] Compare feature sets on validation set:")
    for set_name, columns in feature_sets.items():
        if set_name == full_name:
            # Đã fit ở bước chọn cấu hình, không cần train lại
            rf_metrics, rf_fit_seconds = rf_best["metrics"], rf_best["fit_seconds"]
            dt_metrics, dt_fit_seconds = dt_best["metrics"], dt_best["fit_seconds"]
        else:
            X_train_subset = train_df[columns].to_numpy()
            X_val_subset = val_df[columns].to_numpy()

            rf = make_model("Random Forest", rf_best["params"])
            start = time.perf_counter()
            rf.fit(X_train_subset, y_all)
            rf_fit_seconds = time.perf_counter() - start
            rf_metrics = score_model(rf, X_val_subset, y_val, device_labels)
            del rf

            dt = make_model("Decision Tree", dt_best["params"])
            start = time.perf_counter()
            dt.fit(X_train_subset, y_all)
            dt_fit_seconds = time.perf_counter() - start
            dt_metrics = score_model(dt, X_val_subset, y_val, device_labels)

        selected_names = [
            raw_feature_cols[scaled_cols.index(column)] for column in columns
        ]
        pruning_rows.append(
            {
                "Feature Set": set_name,
                "Num Features": len(columns),
                "Features": json.dumps(selected_names, ensure_ascii=False),
                "RF Validation Accuracy (%)": rf_metrics["Accuracy (%)"],
                "RF Validation Macro F1 (%)": rf_metrics["Macro F1 (%)"],
                "RF Validation Macro F1 Present (%)": rf_metrics["Macro F1 Present (%)"],
                "DT Validation Accuracy (%)": dt_metrics["Accuracy (%)"],
                "DT Validation Macro F1 (%)": dt_metrics["Macro F1 (%)"],
                "DT Validation Macro F1 Present (%)": dt_metrics["Macro F1 Present (%)"],
                "RF Fit Time (s)": round(rf_fit_seconds, 3),
                "DT Fit Time (s)": round(dt_fit_seconds, 3),
            }
        )
        print(
            f"    {set_name}: DT val Acc={dt_metrics['Accuracy (%)']:.2f}%, "
            f"Macro F1={dt_metrics['Macro F1 (%)']:.2f}%"
        )

    pruning_df = pd.DataFrame(pruning_rows)
    pruning_df.to_csv(
        os.path.join(REPORTS_DIR, "feature_pruning_validation_results.csv"),
        index=False,
    )

    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(pruning_df))
    width = 0.2
    series = [
        ("RF Validation Accuracy (%)", "RF Accuracy"),
        ("RF Validation Macro F1 Present (%)", "RF Macro F1 (present classes)"),
        ("DT Validation Accuracy (%)", "DT Accuracy"),
        ("DT Validation Macro F1 Present (%)", "DT Macro F1 (present classes)"),
    ]
    for offset, (column, label) in enumerate(series):
        ax.bar(
            positions + (offset - 1.5) * width,
            pruning_df[column],
            width,
            label=label,
        )

    ax.set_ylabel("Score (%)")
    ax.set_title("Feature pruning comparison on validation set")
    ax.set_xticks(positions)
    ax.set_xticklabels(pruning_df["Feature Set"])
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(
        os.path.join(FIGURES_DIR, "feature_pruning_validation_comparison.png"),
        dpi=300,
    )
    plt.close()

    # Build final Top 8 Edge Decision Tree on full training set
    top8_columns = feature_sets["Top 8 Features"]
    X_all_top8 = train_df[top8_columns].to_numpy()
    X_test_top8 = test_df[top8_columns].to_numpy()

    edge_dt = make_model("Decision Tree", dt_best["params"])
    start = time.perf_counter()
    edge_dt.fit(X_all_top8, y_all)
    edge_final_fit_seconds = time.perf_counter() - start

    joblib.dump(final_rf, os.path.join(MODELS_DIR, "random_forest_final.joblib"))
    joblib.dump(final_dt, os.path.join(MODELS_DIR, "decision_tree_final.joblib"))
    edge_model_path = os.path.join(MODELS_DIR, "edge_decision_tree_top8.joblib")
    joblib.dump(edge_dt, edge_model_path)

    n_full = len(scaled_cols)
    edge_name = f"Decision Tree Top {len(top8_columns)} Edge ({dt_best['config']})"
    final_test_models = [
        (f"Random Forest Full {n_full} ({rf_best['config']})", final_rf, X_test_full, rf_best["fit_seconds"]),
        (f"Decision Tree Full {n_full} ({dt_best['config']})", final_dt, X_test_full, dt_best["fit_seconds"]),
        (edge_name, edge_dt, X_test_top8, edge_final_fit_seconds),
    ]

    final_test_rows = []
    for name, model, X_test, fit_seconds in final_test_models:
        metrics = score_model(model, X_test, y_test, device_labels)
        final_test_rows.append(
            {
                "Model": name,
                "Test days": ", ".join(test_files),
                **metrics,
                "Final fit time (s)": round(fit_seconds, 3),
            }
        )
        print(
            f"[*] Final test {name}: Accuracy={metrics['Accuracy (%)']:.2f}%, "
            f"Macro F1={metrics['Macro F1 (%)']:.2f}% / present={metrics['Macro F1 Present (%)']:.2f}%"
        )

    pd.DataFrame(final_test_rows).to_csv(
        os.path.join(REPORTS_DIR, "hyperparameter_tuning_final_test_results.csv"),
        index=False,
    )

    top8_validation = pruning_df.loc[
        pruning_df["Feature Set"] == "Top 8 Features"
    ].iloc[0]
    top8_names = [
        raw_feature_cols[scaled_cols.index(column)] for column in top8_columns
    ]
    edge_test = next(
        row
        for row in final_test_rows
        if row["Model"] == edge_name
    )

    edge_metadata = {
        "num_features": len(top8_columns),
        "selected_features": top8_names,
        "scaled_columns": top8_columns,
        "macro_f1_label_count": len(device_labels),
        "macro_f1_definition": (
            "Macro F1 over all device labels from dataset_metadata.json; "
            "labels absent from y_true and y_pred score zero"
        ),
        "validation_days": val_files,
        "validation_accuracy": float(top8_validation["DT Validation Accuracy (%)"]),
        "validation_macro_f1": float(top8_validation["DT Validation Macro F1 (%)"]),
        "validation_macro_f1_present": float(top8_validation["DT Validation Macro F1 Present (%)"]),
        "test_days": test_files,
        "test_accuracy": float(edge_test["Accuracy (%)"]),
        "test_macro_f1": float(edge_test["Macro F1 (%)"]),
        "test_macro_f1_present": float(edge_test["Macro F1 Present (%)"]),
        "file_size_kb": round(os.path.getsize(edge_model_path) / 1024, 2),
        "configuration": dt_best["config"],
        "best_params": dt_best["params"],
    }
    edge_metadata_path = os.path.join(MODELS_DIR, "edge_model_metadata.json")
    with open(edge_metadata_path, "w", encoding="utf-8") as f:
        json.dump(edge_metadata, f, indent=4, ensure_ascii=False)

    print("\n[*] Saved CV results, validation comparison, tuned models, and Edge Top 8.")
    print(f"    Search CV results: {cv_results_path}")
    print(f"    Edge model size: {edge_metadata['file_size_kb']:.1f} KiB")
    print("=" * 72)


if __name__ == "__main__":
    main()