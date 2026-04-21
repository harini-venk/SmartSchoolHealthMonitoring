"""
Shared helpers for Smart School Health & Wellness Monitoring.

Security (AES):
    This demo keeps inputs in RAM only inside Streamlit. For production student
    records, encrypt sensitive payloads at rest (e.g., AES-256-GCM) and use TLS
    in transit. Do not persist raw survey rows without policy + consent.
"""

from __future__ import annotations

import re
from io import StringIO
from typing import Any, Dict, List, MutableMapping, Optional, Tuple, Union

import numpy as np
import pandas as pd

# --- Constants ---
MOOD_LABELS = ["happy", "neutral", "stressed"]
MOOD_TO_CODE = {"happy": 0, "neutral": 1, "stressed": 2}
RISK_NAMES = {0: "Low", 1: "Medium", 2: "High"}
HEALTH_NAMES = {0: "Healthy", 1: "At Risk"}

FEATURE_COLUMNS: List[str] = [
    "sleep_duration",
    "stress_level",
    "physical_activity_level",
    "bmi_numeric",
    "heart_rate",
    "water_intake",
    "junk_food_intake",
    "mood_encoded",
    "attendance",
    "study_hours",
    "screen_time",
    "social_interaction",
    "sleep_quality",
    "family_health_history",
    "sedentary",
    "stress_index",
    "lifestyle_score",
    "mental_score",
    "physical_score",
]

RL_ACTIONS = [
    "more_sleep",
    "lower_stress",
    "more_activity",
    "less_junk",
    "more_water",
    "less_screen",
]


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out.columns = [re.sub(r"\s+", "_", str(c).strip().lower()) for c in out.columns]
    return out


def bmi_text_to_numeric(value: Union[str, float, int]) -> int:
    if pd.isna(value):
        return 1
    s = str(value).strip().lower()
    mapping = {
        "underweight": 0,
        "normal": 1,
        "normal weight": 1,
        "overweight": 2,
        "obese": 3,
    }
    return mapping.get(s, 1)


def simulate_lifestyle_columns(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Attach synthetic columns (not in Kaggle CSV) with reproducible RNG."""
    rng = np.random.default_rng(seed)
    n = len(df)
    out = df.copy()
    out["water_intake"] = rng.integers(1, 6, size=n)
    out["junk_food_intake"] = rng.integers(1, 6, size=n)
    out["mood_encoded"] = rng.integers(0, 3, size=n)
    out["attendance"] = rng.integers(50, 101, size=n)
    out["study_hours"] = rng.uniform(1, 8, size=n).round(1)
    out["screen_time"] = rng.uniform(1, 10, size=n).round(1)
    out["social_interaction"] = rng.integers(1, 6, size=n)
    out["sleep_quality"] = rng.integers(1, 6, size=n)
    out["family_health_history"] = rng.integers(0, 2, size=n)
    return out


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    sleep = out["sleep_duration"].clip(lower=0.5)
    act = out["physical_activity_level"]
    scr = out["screen_time"]
    stress = out["stress_level"]
    water = out["water_intake"]
    junk = out["junk_food_intake"]
    social = out["social_interaction"]
    mood = out["mood_encoded"]
    bmi = out["bmi_numeric"]
    hr = out["heart_rate"]

    out["sedentary"] = ((act < 35) & (scr >= 6)).astype(int)
    out["stress_index"] = (stress / sleep).astype(float)

    lifestyle = (
        0.35 * (act / 100.0)
        + 0.25 * (water / 5.0)
        + 0.25 * np.clip((6 - junk) / 5.0, 0, 1)
        + 0.15 * (social / 5.0)
    )
    out["lifestyle_score"] = (lifestyle * 100.0).clip(0, 100)

    # mental_score = mood + stress (mood is 0–2, stress 1–10) → scale to 0–100 for dashboards.
    out["mental_score"] = np.clip((mood.astype(float) + stress.astype(float)) / 12.0 * 100.0, 0, 100)

    phys = (
        (bmi / 3.0) * 25.0
        + np.clip((hr - 50) / 55.0, 0, 1) * 35.0
        + np.clip(sleep / 10.0, 0, 1) * 40.0
    )
    out["physical_score"] = phys.clip(0, 100)
    return out


def health_status_from_rules(df: pd.DataFrame) -> pd.Series:
    at_risk = (
        (df["sleep_duration"] < 6)
        | (df["stress_level"] > 7)
        | (df["physical_activity_level"] < 30)
    )
    return at_risk.astype(int)


def risk_level_from_rules(df: pd.DataFrame, health: pd.Series) -> pd.Series:
    """
    Low / Medium / High using lifestyle + mental load + core health flags.
    """
    score = np.zeros(len(df), dtype=float)
    score += np.where(df["sleep_duration"] < 5, 3, np.where(df["sleep_duration"] < 6, 2, 0))
    score += np.where(df["stress_level"] >= 9, 3, np.where(df["stress_level"] > 7, 2, 0))
    score += np.where(df["physical_activity_level"] < 20, 3, np.where(df["physical_activity_level"] < 30, 2, 0))
    score += np.where(df["junk_food_intake"] >= 4, 1.5, 0)
    score += np.where(df["water_intake"] <= 2, 1.5, 0)
    score += np.where(df["mood_encoded"] == 2, 1.5, 0)
    score += np.where(df["screen_time"] >= 8, 1.5, 0)
    score += np.where(df["sedentary"] == 1, 1.0, 0)
    score += health.to_numpy() * 1.5

    risk = np.zeros(len(df), dtype=int)
    risk[score >= 6.5] = 2
    risk[(score >= 3.0) & (score < 6.5)] = 1
    risk[(score < 3.0) & (health.to_numpy() == 1)] = 1
    return pd.Series(risk, index=df.index)


def overall_health_score_row(row: pd.Series) -> int:
    """Single 0–100 score: blend lifestyle, mental, physical (higher is better)."""
    lifestyle = float(row["lifestyle_score"])
    mental = float(row["mental_score"])
    physical = float(row["physical_score"])
    mental_well = 100.0 - mental
    raw = 0.38 * lifestyle + 0.32 * mental_well + 0.30 * physical
    return int(np.clip(round(raw), 0, 100))


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    return df[FEATURE_COLUMNS].astype(float)


def prepare_training_frame(raw: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    df = clean_column_names(raw)
    need = ["sleep_duration", "stress_level", "physical_activity_level", "bmi_category", "heart_rate"]
    missing_core = [c for c in need if c not in df.columns]
    if missing_core:
        raise ValueError(f"Dataset missing core columns: {missing_core}")

    out = df[need].copy()
    out["bmi_numeric"] = out["bmi_category"].apply(bmi_text_to_numeric)
    out = out.drop(columns=["bmi_category"], errors="ignore")
    out = simulate_lifestyle_columns(out)
    out = add_derived_features(out)
    y_health = health_status_from_rules(out)
    y_risk = risk_level_from_rules(out, y_health)
    return out, y_health, y_risk


def row_from_user_inputs(values: Dict[str, Any]) -> pd.DataFrame:
    """Build a single-row dataframe matching training features."""
    mood_c = MOOD_TO_CODE.get(str(values["mood"]).lower(), 1)
    row = pd.DataFrame(
        [
            {
                "sleep_duration": float(values["sleep_duration"]),
                "stress_level": int(values["stress_level"]),
                "physical_activity_level": int(values["physical_activity_level"]),
                "bmi_numeric": int(values["bmi_numeric"]),
                "heart_rate": int(values["heart_rate"]),
                "water_intake": int(values["water_intake"]),
                "junk_food_intake": int(values["junk_food_intake"]),
                "mood_encoded": mood_c,
                "attendance": int(values["attendance"]),
                "study_hours": float(values["study_hours"]),
                "screen_time": float(values["screen_time"]),
                "social_interaction": int(values["social_interaction"]),
                "sleep_quality": int(values["sleep_quality"]),
                "family_health_history": int(values["family_health_history"]),
            }
        ]
    )
    row = add_derived_features(row)
    return row


def percentile_rank(series: np.ndarray, value: float) -> float:
    if len(series) == 0:
        return 50.0
    s = np.sort(series.astype(float))
    return float(np.mean(s <= value) * 100.0)


def pick_top_factors(importances: Dict[str, float], k: int = 3) -> List[Tuple[str, float]]:
    ranked = sorted(importances.items(), key=lambda x: abs(x[1]), reverse=True)
    return ranked[:k]


def q_learning_update(
    q_table: MutableMapping[str, MutableMapping[str, float]],
    state: str,
    action: str,
    reward: float,
    learning_rate: float = 0.35,
) -> float:
    if state not in q_table:
        q_table[state] = {}
    if action not in q_table[state]:
        q_table[state][action] = 0.0
    old = q_table[state][action]
    new = old + learning_rate * (reward - old)
    q_table[state][action] = new
    return new


def recommendation_plan(row: pd.Series, health_pred: int, risk_pred: int) -> Dict[str, Any]:
    """
    Personalized text goals: target weakest contributors using simple heuristics.
    """
    tips: List[str] = []
    goals: List[str] = []

    if row["sleep_duration"] < 7:
        tips.append("Sleep is a top lever — aim for +45–60 minutes on school nights.")
        goals.append("Add 30–45 min sleep, 4 nights this week")
    if row["stress_level"] >= 6:
        tips.append("Stress is elevated — try 5-minute breathing breaks between classes.")
        goals.append("3 breathing breaks per school day")
    if row["physical_activity_level"] < 45:
        tips.append("Movement is below ideal — add a brisk 10-minute walk after lunch.")
        goals.append("+10 minutes activity daily")
    if row["junk_food_intake"] >= 4:
        tips.append("Junk food frequency is high — swap one snack/day for fruit or yogurt.")
        goals.append("Replace 1 junk snack per day")
    if row["water_intake"] <= 2:
        tips.append("Hydration looks low — carry a refillable bottle between periods.")
        goals.append("+1 water bottle refills per day")
    if row["screen_time"] >= 7:
        tips.append("Screen time may be crowding out recovery — set a wind-down alarm.")
        goals.append("Stop recreational screens 45 min before bed")

    if not tips:
        tips.append("Great balance — keep routines steady and protect sleep on busy weeks.")

    weakest = pick_top_factors(
        {
            "sleep": max(0, 8 - row["sleep_duration"]),
            "stress": row["stress_level"],
            "activity_gap": max(0, 60 - row["physical_activity_level"]),
            "junk": row["junk_food_intake"],
            "water_gap": max(0, 4 - row["water_intake"]),
            "screen": row["screen_time"],
        },
        k=1,
    )[0][0]

    return {
        "tips": tips[:5],
        "goals": goals[:4],
        "weakest_area": weakest,
        "health_pred": health_pred,
        "risk_pred": risk_pred,
    }


def report_csv_bytes(inputs: Dict[str, Any], outputs: Dict[str, Any]) -> bytes:
    row = {**inputs, **outputs}
    df = pd.DataFrame([row])
    buf = StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode("utf-8")


def generate_fallback_kaggle_like_csv(n: int = 400, seed: int = 7) -> pd.DataFrame:
    """Synthetic dataset with the same columns as the Kaggle file if download is missing."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        sleep = float(np.round(rng.uniform(4.0, 9.5), 1))
        stress = int(rng.integers(3, 11))
        activity = int(rng.integers(10, 95))
        bmi = rng.choice(["Normal", "Overweight", "Obese", "Normal", "Overweight"])
        hr = int(rng.integers(55, 105))
        rows.append(
            {
                "Person ID": i + 1,
                "Gender": rng.choice(["Male", "Female"]),
                "Age": int(rng.integers(16, 22)),
                "Occupation": "Student",
                "Sleep Duration": sleep,
                "Quality of Sleep": int(rng.integers(3, 10)),
                "Physical Activity Level": activity,
                "Stress Level": stress,
                "BMI Category": bmi,
                "Blood Pressure": "120/80",
                "Heart Rate": hr,
                "Daily Steps": int(activity * 120),
                "Sleep Disorder": rng.choice(["None", "None", "None", "Insomnia"]),
            }
        )
    return pd.DataFrame(rows)


def ensure_dataset_csv(path: str) -> pd.DataFrame:
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.is_file():
        return pd.read_csv(p)
    df = generate_fallback_kaggle_like_csv()
    df.to_csv(p, index=False)
    return df
