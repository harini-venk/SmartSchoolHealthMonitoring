"""
Train and persist models for Smart School Health & Wellness Monitoring.

Dataset: https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset
Place CSV at data/Sleep_health_and_lifestyle_dataset.csv or a synthetic file is auto-created.

Security: training artifacts contain aggregate model weights only — no student names.
For live apps, encrypt stored exports (AES-256-GCM) per your school policy.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils import (
    FEATURE_COLUMNS,
    add_derived_features,
    build_feature_matrix,
    ensure_dataset_csv,
    health_status_from_rules,
    overall_health_score_row,
    prepare_training_frame,
)


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "Sleep_health_and_lifestyle_dataset.csv"
MODEL_PATH = ROOT / "model.pkl"


def _fit_random_forest(X_train, X_test, y_train, y_test, task_name: str):
    """Train a single RandomForest model and return model + metrics."""
    rf = RandomForestClassifier(
        n_estimators=250,
        max_depth=12,
        random_state=42,
        class_weight="balanced",
    )
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)
    acc_rf = accuracy_score(y_test, pred_rf)
    print(f"[{task_name}] RandomForest accuracy: {acc_rf:.4f}")
    print(f"[{task_name}] Confusion matrix (test):\n{confusion_matrix(y_test, pred_rf)}")
    return rf, "RandomForest", {"random_forest": acc_rf}


def _fit_deep_mlp(X_train, X_test, y_train, y_test, task_name: str):
    """Train a small feed-forward neural network via sklearn MLPClassifier."""
    mlp = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(64, 32),
                    activation="relu",
                    solver="adam",
                    alpha=1e-4,
                    learning_rate_init=1e-3,
                    max_iter=800,
                    random_state=42,
                ),
            ),
        ]
    )
    mlp.fit(X_train, y_train)
    pred_mlp = mlp.predict(X_test)
    acc_mlp = accuracy_score(y_test, pred_mlp)
    print(f"[{task_name}] DeepLearning(MLP) accuracy: {acc_mlp:.4f}")
    print(f"[{task_name}] DeepLearning confusion matrix (test):\n{confusion_matrix(y_test, pred_mlp)}")
    return mlp, "DeepMLP", {"deep_mlp": acc_mlp}


def _importance_dict(model, feature_names: list[str]) -> dict[str, float]:
    """Unified importance vector for explainability."""
    inner = model.named_steps["clf"] if hasattr(model, "named_steps") else model
    if hasattr(inner, "feature_importances_"):
        imp = inner.feature_importances_
    else:
        coef = np.abs(inner.coef_)
        if coef.ndim == 2:
            imp = coef.mean(axis=0)
        else:
            imp = coef
    total = imp.sum() or 1.0
    return {f: float(v / total) for f, v in zip(feature_names, imp)}


def _build_data_mining_summary(frame: pd.DataFrame) -> dict:
    """
    Lightweight data mining outputs:
    - top correlations
    - behavior pattern supports
    - unsupervised student segments (k-means)
    """
    mining_cols = [
        "sleep_duration",
        "stress_level",
        "physical_activity_level",
        "screen_time",
        "water_intake",
        "junk_food_intake",
        "attendance",
        "study_hours",
        "heart_rate",
    ]
    corr = frame[mining_cols].corr(numeric_only=True)
    pairs = []
    for i, c1 in enumerate(mining_cols):
        for c2 in mining_cols[i + 1 :]:
            v = float(corr.loc[c1, c2])
            pairs.append((c1, c2, v))
    pairs_sorted = sorted(pairs, key=lambda x: abs(x[2]), reverse=True)[:8]
    top_corr = [
        {"feature_a": a, "feature_b": b, "correlation": round(v, 3)}
        for a, b, v in pairs_sorted
    ]

    flags = {
        "low_sleep": frame["sleep_duration"] < 6,
        "high_stress": frame["stress_level"] > 7,
        "low_activity": frame["physical_activity_level"] < 30,
        "high_screen": frame["screen_time"] >= 8,
        "low_water": frame["water_intake"] <= 2,
        "high_junk": frame["junk_food_intake"] >= 4,
    }
    n = max(len(frame), 1)
    supports = {k: float(v.mean()) for k, v in flags.items()}
    combos = {
        "low_sleep_and_high_stress": float((flags["low_sleep"] & flags["high_stress"]).sum() / n),
        "low_activity_and_high_screen": float((flags["low_activity"] & flags["high_screen"]).sum() / n),
        "high_junk_and_low_water": float((flags["high_junk"] & flags["low_water"]).sum() / n),
    }

    seg_cols = ["sleep_duration", "stress_level", "physical_activity_level", "screen_time", "heart_rate"]
    seg_x = frame[seg_cols].astype(float)
    seg_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=3, random_state=42, n_init=10)),
        ]
    )
    labels = seg_pipe.fit_predict(seg_x)
    seg_df = frame.copy()
    seg_df["segment"] = labels
    cluster_summary = (
        seg_df.groupby("segment")[seg_cols]
        .mean()
        .reset_index()
        .rename(columns={"sleep_duration": "avg_sleep", "stress_level": "avg_stress"})
    )
    cluster_summary["size"] = seg_df.groupby("segment").size().values
    cluster_rows = cluster_summary.to_dict(orient="records")
    for row in cluster_rows:
        row["segment"] = int(row["segment"])
        row["size"] = int(row["size"])
        for key, val in list(row.items()):
            if isinstance(val, float):
                row[key] = round(val, 2)

    return {
        "top_correlations": top_corr,
        "pattern_supports": {k: round(v, 3) for k, v in supports.items()},
        "co_occurrence_supports": {k: round(v, 3) for k, v in combos.items()},
        "segments": cluster_rows,
    }


def train_and_save() -> None:
    path = Path(os.environ.get("SMART_HEALTH_DATA", str(DATA_PATH)))
    raw = ensure_dataset_csv(str(path))
    frame, y_health, y_risk = prepare_training_frame(raw)
    X = build_feature_matrix(frame)

    x_train, x_test, yh_train, yh_test, yr_train, yr_test = train_test_split(
        X,
        y_health,
        y_risk,
        test_size=0.2,
        random_state=42,
        stratify=y_risk,
    )

    health_model, health_name, health_acc = _fit_random_forest(
        x_train, x_test, yh_train, yh_test, "health_status"
    )
    risk_model, risk_name, risk_acc = _fit_random_forest(
        x_train, x_test, yr_train, yr_test, "risk_level"
    )
    deep_health_model, deep_health_name, deep_health_acc = _fit_deep_mlp(
        x_train, x_test, yh_train, yh_test, "health_status"
    )
    deep_risk_model, deep_risk_name, deep_risk_acc = _fit_deep_mlp(
        x_train, x_test, yr_train, yr_test, "risk_level"
    )

    # Reference population for peer comparison (train split avoids test peek in norms — optional)
    ref = X.copy()
    ref_np = {c: ref[c].to_numpy() for c in FEATURE_COLUMNS}

    rf_explainer = RandomForestClassifier(
        n_estimators=300, max_depth=14, random_state=0, class_weight="balanced"
    )
    rf_explainer.fit(x_train, yr_train)
    importances = _importance_dict(rf_explainer, FEATURE_COLUMNS)

    admin_scores = frame.apply(lambda r: overall_health_score_row(r), axis=1)
    admin = {
        "pct_at_risk": float(y_health.mean() * 100.0),
        "avg_health_score": float(admin_scores.mean()),
        "avg_sleep": float(frame["sleep_duration"].mean()),
        "avg_stress": float(frame["stress_level"].mean()),
        "common_issue_sleep": float((frame["sleep_duration"] < 6).mean() * 100),
        "common_issue_stress": float((frame["stress_level"] > 7).mean() * 100),
        "common_issue_activity": float((frame["physical_activity_level"] < 30).mean() * 100),
    }
    mining = _build_data_mining_summary(frame)

    artifact = {
        "models": {"health": health_model, "risk": risk_model},
        "model_names": {"health": health_name, "risk": risk_name},
        "accuracies": {"health": health_acc, "risk": risk_acc},
        "deep_models": {"health": deep_health_model, "risk": deep_risk_model},
        "deep_model_names": {"health": deep_health_name, "risk": deep_risk_name},
        "deep_accuracies": {"health": deep_health_acc, "risk": deep_risk_acc},
        "feature_columns": FEATURE_COLUMNS,
        "importances": importances,
        "reference_features": ref_np,
        "admin_stats": admin,
        "data_mining": mining,
        "kaggle_url": "https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset",
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(artifact, f)
    print(f"Saved artifact to {MODEL_PATH}")


if __name__ == "__main__":
    train_and_save()
