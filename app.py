"""
Smart School Health & Wellness Monitoring — Streamlit dashboard.

Security: inputs and reports stay in session RAM unless you explicitly download.
For regulated environments, use TLS + AES-256-GCM before any durable storage.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from utils import (
    MOOD_LABELS,
    HEALTH_NAMES,
    RISK_NAMES,
    build_feature_matrix,
    overall_health_score_row,
    percentile_rank,
    pick_top_factors,
    q_learning_update,
    recommendation_plan,
    report_csv_bytes,
    row_from_user_inputs,
)


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "model.pkl"
BMI_OPTIONS = ["Underweight", "Normal", "Overweight", "Obese"]
BMI_MAP = {"Underweight": 0, "Normal": 1, "Overweight": 2, "Obese": 3}

# Friendlier labels for internal "weakest area" codes from utils.recommendation_plan
WEAKEST_LABELS = {
    "sleep": "Sleep & rest",
    "stress": "Stress load",
    "activity_gap": "Daily movement",
    "junk": "Food choices",
    "water_gap": "Hydration",
    "screen": "Screen time",
}


def _mpl_dark():
    """Charts match the dark app surface."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#0f172a",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "axes.titlecolor": "#f8fafc",
            "text.color": "#e2e8f0",
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "legend.facecolor": "#111827",
            "legend.edgecolor": "#334155",
            "legend.labelcolor": "#e2e8f0",
            "grid.color": "#334155",
            "grid.alpha": 0.45,
        }
    )


def inject_css():
    st.markdown(
        """
        <style>
            /* ---- Dark theme ---- */
            .stApp {
                background: linear-gradient(160deg, #020617 0%, #0f172a 55%, #111827 100%);
                color: #e2e8f0;
            }
            [data-testid="stAppViewContainer"] {
                background: transparent;
            }
            [data-testid="stHeader"] {
                background: rgba(2, 6, 23, 0.96);
                border-bottom: 1px solid #1f2937;
            }
            .main .block-container {
                max-width: 1060px;
                padding-top: 0.5rem;
                color: #e2e8f0;
            }
            .main h1, .main h2, .main h3, .main h4, .main p, .main li, .main span, label {
                color: #f8fafc !important;
            }
            .main a { color: #7dd3fc !important; }
            [data-testid="stCaption"] { color: #94a3b8 !important; }

            /* Metrics */
            [data-testid="stMetricValue"] {
                font-size: 1.25rem;
                font-weight: 700;
                color: #f8fafc !important;
            }
            [data-testid="stMetricLabel"] { color: #94a3b8 !important; }
            [data-testid="stMetricDelta"] { color: #cbd5e1 !important; }

            /* Tabs */
            .stTabs [data-baseweb="tab-list"] {
                background-color: #111827;
                border-radius: 10px;
                border: 1px solid #1f2937;
                gap: 0.2rem;
                padding: 0.2rem;
            }
            .stTabs [data-baseweb="tab"] {
                color: #94a3b8;
                border-radius: 7px;
                padding: 0.35rem 0.75rem;
            }
            .stTabs [aria-selected="true"] {
                color: #f8fafc !important;
                background-color: #1e293b !important;
                font-weight: 600;
            }

            /* Sidebar (if used later) */
            [data-testid="stSidebar"] {
                background: #020617;
                border-right: 1px solid #1f2937;
            }
            [data-testid="stSidebar"] .block-container { color: #e2e8f0; }

            /* Widgets */
            .stSlider label, .stSelectbox label, .stMultiSelect label, .stTextInput label,
            .stNumberInput label, .stCheckbox label { color: #cbd5e1 !important; }
            div[data-baseweb="select"] > div {
                background-color: #1e293b !important;
                border-color: #334155 !important;
                color: #f1f5f9 !important;
            }
            [data-baseweb="input"] { background-color: #1e293b !important; color: #f8fafc !important; }
            .stCheckbox [data-testid="stMarkdownContainer"] p { color: #cbd5e1 !important; }

            /* Dividers */
            hr { border-color: #1f2937 !important; }

            /* Info / success / warning / error — soften for dark */
            div[data-testid="stAlert"] {
                background-color: #111827 !important;
                border: 1px solid #334155 !important;
                color: #e2e8f0 !important;
                border-radius: 10px;
            }

            /* Expanders */
            .streamlit-expanderHeader {
                background-color: #111827;
                color: #f1f5f9 !important;
                border: 1px solid #334155;
                border-radius: 8px;
            }
            details { border: 1px solid #1f2937; border-radius: 8px; }

            /* Code / download row */
            .stDownloadButton button { border-radius: 10px; }

            /* Primary actions */
            .stButton > button[kind="primary"] {
                background: linear-gradient(90deg, #2563eb, #6366f1) !important;
                color: #ffffff !important;
                border: 1px solid #3b82f6 !important;
                font-weight: 600 !important;
            }
            .stButton > button[kind="secondary"] {
                background-color: #1f2937 !important;
                color: #f1f5f9 !important;
                border: 1px solid #374151 !important;
            }

            /* Native charts (line/area) sit on card surface */
            [data-testid="stVegaLiteChart"], [data-testid="stArrowVegaLiteChart"] {
                background-color: #0f172a !important;
                border-radius: 10px;
                border: 1px solid #1f2937;
                padding: 0.25rem;
            }

            /* JSON / code blocks */
            .stJson, pre {
                background-color: #020617 !important;
                color: #e2e8f0 !important;
                border: 1px solid #1f2937 !important;
                border-radius: 8px;
            }

            /* Cards (HTML blocks) */
            .block-card {
                border: 1px solid #334155;
                border-radius: 12px;
                padding: 0.9rem 1rem;
                background: #111827;
                margin-bottom: 0.65rem;
                color: #e2e8f0;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def section_title(num: str, title: str, subtitle: str | None = None):
    st.markdown(f"### {num} {title}")
    if subtitle:
        st.caption(subtitle)


@st.cache_resource(show_spinner=False)
def load_artifact(model_mtime: float):
    # model_mtime is a cache key so Streamlit reloads when model.pkl changes.
    if not MODEL_PATH.is_file():
        raise FileNotFoundError("Run `python model.py` first to create model.pkl")
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def _rebuild_data_mining_from_reference(art: dict) -> dict | None:
    """
    Backward-compatible fallback: reconstruct data-mining summary when older model.pkl
    lacks 'data_mining'. Uses reference feature arrays saved in artifact.
    """
    ref = art.get("reference_features")
    if not ref or not isinstance(ref, dict):
        return None
    try:
        frame = pd.DataFrame(ref)
    except Exception:
        return None
    if frame.empty:
        return None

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
    usable = [c for c in mining_cols if c in frame.columns]
    if len(usable) < 3:
        return None

    corr = frame[usable].corr(numeric_only=True)
    pairs = []
    for i, c1 in enumerate(usable):
        for c2 in usable[i + 1 :]:
            v = float(corr.loc[c1, c2])
            pairs.append((c1, c2, v))
    pairs_sorted = sorted(pairs, key=lambda x: abs(x[2]), reverse=True)[:8]
    top_corr = [
        {"feature_a": a, "feature_b": b, "correlation": round(v, 3)}
        for a, b, v in pairs_sorted
    ]

    flags = {
        "low_sleep": frame.get("sleep_duration", pd.Series([0] * len(frame))) < 6,
        "high_stress": frame.get("stress_level", pd.Series([0] * len(frame))) > 7,
        "low_activity": frame.get("physical_activity_level", pd.Series([0] * len(frame))) < 30,
        "high_screen": frame.get("screen_time", pd.Series([0] * len(frame))) >= 8,
        "low_water": frame.get("water_intake", pd.Series([0] * len(frame))) <= 2,
        "high_junk": frame.get("junk_food_intake", pd.Series([0] * len(frame))) >= 4,
    }
    n = max(len(frame), 1)
    supports = {k: float(v.mean()) for k, v in flags.items()}
    combos = {
        "low_sleep_and_high_stress": float((flags["low_sleep"] & flags["high_stress"]).sum() / n),
        "low_activity_and_high_screen": float((flags["low_activity"] & flags["high_screen"]).sum() / n),
        "high_junk_and_low_water": float((flags["high_junk"] & flags["low_water"]).sum() / n),
    }

    # Simple quantile-based segments (no refit required on old artifacts).
    stress_q = frame["stress_level"].quantile(0.66) if "stress_level" in frame else 7
    sleep_q = frame["sleep_duration"].quantile(0.33) if "sleep_duration" in frame else 6
    activity_q = frame["physical_activity_level"].quantile(0.33) if "physical_activity_level" in frame else 30
    seg = np.where(
        (frame.get("stress_level", 0) >= stress_q) & (frame.get("sleep_duration", 10) <= sleep_q),
        2,
        np.where(frame.get("physical_activity_level", 100) <= activity_q, 1, 0),
    )
    seg_df = frame.copy()
    seg_df["segment"] = seg
    seg_cols = [c for c in ["sleep_duration", "stress_level", "physical_activity_level", "screen_time", "heart_rate"] if c in seg_df.columns]
    summary = seg_df.groupby("segment")[seg_cols].mean().reset_index()
    summary["size"] = seg_df.groupby("segment").size().values
    rows = summary.to_dict(orient="records")
    for row in rows:
        row["segment"] = int(row["segment"])
        row["size"] = int(row["size"])
        for k, v in list(row.items()):
            if isinstance(v, float):
                row[k] = round(v, 2)

    return {
        "top_correlations": top_corr,
        "pattern_supports": {k: round(v, 3) for k, v in supports.items()},
        "co_occurrence_supports": {k: round(v, 3) for k, v in combos.items()},
        "segments": rows,
    }


def plot_gauge(score: int) -> plt.Figure:
    _mpl_dark()
    fig, ax = plt.subplots(figsize=(7, 2.2), dpi=110)
    ax.barh([0], [score], height=0.5, color="#22c55e", alpha=0.9)
    ax.barh([0], [100 - score], left=score, height=0.5, color="#334155", alpha=0.95)
    ax.axvline(60, color="#f59e0b", linestyle="--", linewidth=1, alpha=0.7)
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xlabel("0–100 (higher is better)")
    ax.set_title(f"Overall health score: {score}", loc="left", fontweight="600")
    fig.tight_layout()
    return fig


def plot_importance(imp: dict[str, float], top_n: int = 12) -> plt.Figure:
    _mpl_dark()
    items = sorted(imp.items(), key=lambda x: x[1], reverse=True)[:top_n]
    names = [i[0] for i in items][::-1]
    vals = [i[1] for i in items][::-1]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=110)
    colors = sns.color_palette("viridis", n_colors=max(len(names), 1))
    ax.barh(names, vals, color=colors)
    ax.set_xlabel("Relative importance (model explainer)")
    ax.set_title("What the AI weighed most for similar students", loc="left", fontweight="600")
    fig.tight_layout()
    return fig


def plot_risk_pie(proba: np.ndarray) -> plt.Figure:
    _mpl_dark()
    fig, ax = plt.subplots(figsize=(4, 4), dpi=110)
    labels = ["Low", "Medium", "High"]
    colors = ["#34d399", "#fbbf24", "#f87171"]
    wedges, texts, autotexts = ax.pie(
        proba,
        labels=labels,
        autopct="%1.0f%%",
        colors=colors,
        startangle=140,
        wedgeprops={"edgecolor": "#1e293b", "linewidth": 1.2},
    )
    for t in texts:
        t.set_color("#f8fafc")
    for t in autotexts:
        t.set_color("#020617")
        t.set_fontweight("600")
    ax.set_title("How sure the model is about each risk band", fontweight="600")
    fig.tight_layout()
    return fig


def plot_peer_bars(user_vals: dict, means: dict, keys: list[str]) -> plt.Figure:
    _mpl_dark()
    fig, ax = plt.subplots(figsize=(8, 4), dpi=110)
    x = np.arange(len(keys))
    w = 0.35
    ax.bar(x - w / 2, [user_vals[k] for k in keys], w, label="You", color="#4f46e5", alpha=0.85)
    ax.bar(x + w / 2, [means[k] for k in keys], w, label="Dataset average", color="#94a3b8", alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(keys, rotation=25, ha="right")
    ax.legend()
    ax.set_title("You vs typical values in the training data", loc="left", fontweight="600")
    fig.tight_layout()
    return fig


def render_questionnaire(*, show_page_heading: bool = True) -> dict:
    """Questionnaire in the main area (never the sidebar)."""
    if show_page_heading:
        st.caption(
            "One student at a time. Press **Check my health** when ready — answers stay in this browser tab only."
        )

    st.markdown("### Core health (sleep, stress, body)")
    c1, c2 = st.columns(2)
    with c1:
        sleep = st.slider("Hours of sleep per night", 3.0, 10.0, 7.0, 0.1, help="Average on a school night.")
        stress = st.slider("Stress level (1 = calm, 10 = overwhelmed)", 1, 10, 5)
        activity = st.slider(
            "Physical activity (minutes per day)", 0, 120, 40, help="Walking, PE, sports count."
        )
    with c2:
        bmi_label = st.selectbox("BMI category (approximate)", BMI_OPTIONS, index=1)
        heart = st.slider("Resting heart rate (beats per minute)", 50, 120, 72)

    st.markdown("### Lifestyle (food, screens, study)")
    l1, l2, l3 = st.columns(3)
    with l1:
        water = st.slider("Water intake (1 = low … 5 = plenty)", 1, 5, 3)
        junk = st.slider("Junk snacks (1 = rare … 5 = often)", 1, 5, 3)
    with l2:
        screen = st.slider("Recreational screen time (hours)", 1.0, 10.0, 4.0, 0.5)
        study = st.slider("Homework / study hours", 1.0, 8.0, 3.0, 0.25)
    with l3:
        social = st.slider("Friends / clubs time (1–5)", 1, 5, 3, help="Social connection.")

    st.markdown("### Wellbeing & school context")
    w1, w2 = st.columns(2)
    with w1:
        mood = st.selectbox("Overall mood lately", [m.capitalize() for m in MOOD_LABELS], index=1)
        sleep_q = st.slider("How rested you feel (1–5)", 1, 5, 3)
    with w2:
        attendance = st.slider("School attendance (%)", 50, 100, 92)
        family = st.checkbox(
            "Family history of diabetes, heart disease, or similar (yes/no)", value=False
        )

    st.markdown("")  # spacing
    run = st.button("Check my health", type="primary", use_container_width=True)

    return {
        "sleep_duration": sleep,
        "stress_level": stress,
        "physical_activity_level": int(activity),
        "bmi_numeric": BMI_MAP[bmi_label],
        "heart_rate": heart,
        "water_intake": water,
        "junk_food_intake": junk,
        "mood": mood.lower(),
        "attendance": attendance,
        "study_hours": study,
        "screen_time": screen,
        "social_interaction": social,
        "sleep_quality": sleep_q,
        "family_health_history": 1 if family else 0,
        "run": run,
    }


def render_assessment_intro(has_saved_run: bool):
    """Only nudge new users; if a run exists, a short caption avoids clutter above the form."""
    if not has_saved_run:
        st.markdown(
            """
            <div class="block-card" style="background:#dbeafe;border-color:#93c5fd;">
            <strong style="color:#1e3a8a;">Start here</strong><br/>
            <span style="color:#1e3a8a;font-size:0.95rem;">
            Fill in this quick wellness form, then click <b>Check my health</b>. Your summary appears <b>on this same page</b>
            under <b>Step 2 · Your results</b>. You can open other tabs after that.
            </span></div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.caption(
            "You already have a result on this page — change any answers above and tap **Check my health** "
            "to refresh **Step 2**. Open **Charts** or **Habit check-in** for more."
        )


def render_results_panel(bundle: dict) -> None:
    """Summary, scores, tips, goals, and export — shown directly under the questionnaire."""
    row = bundle["row"]
    h_pred = bundle["h_pred"]
    r_pred = bundle["r_pred"]
    risk_name = RISK_NAMES[r_pred]
    health_name = HEALTH_NAMES[h_pred]
    deep_health_name = HEALTH_NAMES.get(bundle.get("deep_h_pred", h_pred), health_name)
    deep_risk_name = RISK_NAMES.get(bundle.get("deep_r_pred", r_pred), risk_name)

    section_title("1", "Your wellness snapshot", "Simple readout from the AI model.")
    if r_pred == 2 or h_pred == 1:
        st.error(
            "Let's take extra care today — sleep, stress, or movement may need attention. "
            "Please talk with a parent, teacher, or school nurse if needed."
        )
    elif r_pred == 1:
        st.warning("You're doing okay, and a few small habit changes can help you feel better.")
    else:
        st.success("Great job! Your current habits look balanced — keep it up.")

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Health status", health_name)
    with c2:
        st.metric("Risk level", risk_name)
    with c3:
        st.metric("Overall score", f"{bundle['overall']} / 100")
    with c4:
        st.metric("Mostly sitting + screens?", "Yes" if int(row["sedentary"]) == 1 else "No")

    if "deep_h_pred" in bundle and "deep_r_pred" in bundle:
        st.caption(
            f"Deep model check (MLP): Health = **{deep_health_name}**, Risk = **{deep_risk_name}**"
        )

    section_title("2", "Your score cards", "Higher is better for overall, physical, and lifestyle scores.")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.metric("Physical wellness", f"{bundle['physical']:.0f}")
    with m2:
        st.metric("Mind & stress score", f"{bundle['mental']:.0f}")
    with m3:
        st.metric("Lifestyle balance", f"{bundle['lifestyle']:.0f}")

    section_title("3", "What to improve first")
    weakest_key = bundle["plan"]["weakest_area"]
    weakest_pretty = WEAKEST_LABELS.get(weakest_key, weakest_key.replace("_", " ").title())
    st.info(f"**Priority area:** {weakest_pretty}")
    for t in bundle["plan"]["tips"]:
        st.markdown(f"- {t}")

    section_title("4", "Mini goals for this week")
    for i, g in enumerate(bundle["plan"]["goals"]):
        st.checkbox(g, key=f"goal_{i}")

    section_title("5", "Download your report")
    out_payload = {
        "health_status": health_name,
        "risk_level": risk_name,
        "overall_score": bundle["overall"],
        "physical_score": round(bundle["physical"], 1),
        "mental_score": round(bundle["mental"], 1),
        "lifestyle_score": round(bundle["lifestyle"], 1),
        "top_factor_1": bundle["top3"][0][0] if bundle["top3"] else "",
    }
    csv_bytes = report_csv_bytes(bundle["inp"], out_payload)
    st.download_button(
        "Download CSV summary",
        data=csv_bytes,
        file_name="wellness_report.csv",
        mime="text/csv",
        use_container_width=True,
    )


def render_habit_checkin(bundle: dict):
    """
    End-user habit check-in: plain language, tied to THIS student's tips.
    Behind the scenes we still update a small Q-table (session only) for the coursework RL requirement.
    """
    if "habit_log" not in st.session_state:
        st.session_state.habit_log = []
    if "habit_streak" not in st.session_state:
        st.session_state.habit_streak = 0

    tips = bundle["plan"]["tips"]
    risk_label = RISK_NAMES[bundle["r_pred"]]
    # RL "state" groups similar situations (used only in session memory).
    state = f"{risk_label}_profile"

    st.markdown("### Which tip did you try?")
    st.caption(
        "Pick one suggestion, then tap a button. Celebrate what worked and keep trying small steps. "
        "Nothing is uploaded or saved to disk — this browser tab only."
    )

    st.markdown(
        f"**Current risk band (from the model):** {risk_label}  \n"
        f"Below are **your** personalized suggestions from this run."
    )

    for i, tip in enumerate(tips):
        st.markdown(f"---  \n**Suggestion {i + 1} of {len(tips)}**", unsafe_allow_html=True)
        st.write(tip)
        c1, c2 = st.columns(2)
        action_key = f"suggestion_{i}"
        with c1:
            if st.button("Yes! I tried this", key=f"habit_ok_{i}", use_container_width=True):
                q_learning_update(st.session_state.q_table, state, action_key, 1.0)
                st.session_state.habit_streak = int(st.session_state.habit_streak) + 1
                st.session_state.habit_log.insert(
                    0,
                    f"Marked **helpful** for suggestion {i + 1}.",
                )
                st.balloons()
                st.rerun()
        with c2:
            if st.button("Not yet", key=f"habit_skip_{i}", use_container_width=True):
                q_learning_update(st.session_state.q_table, state, action_key, -1.0)
                # Streak counts helpful follow-ups only — "not yet" does not reduce it.
                st.session_state.habit_log.insert(
                    0,
                    f"Marked **not yet** for suggestion {i + 1} — that's OK; small steps still count.",
                )
                st.rerun()

    st.divider()
    st.markdown("#### Encouragement this session")
    st.metric("Positive check-ins ( streak )", int(st.session_state.habit_streak))
    if st.session_state.habit_log:
        st.caption("Latest messages")
        for line in st.session_state.habit_log[:5]:
            st.markdown(f"- {line}")

    with st.expander("Why is this here? (for teachers / coursework)", expanded=False):
        st.markdown(
            """
            This screen satisfies a **reinforcement learning** exercise: each button applies a small
            **reward (+1)** or **penalty (−1)** and updates a **Q-value** stored only in your session
            (a Python dictionary). In a real product you would replace this with secure analytics.

            **This is not therapy** and does not change the medical model — it only records what felt doable.
            """
        )
        st.caption("Raw Q-table (session memory, technical)")
        st.json(st.session_state.q_table)


def render_data_mining_tab(art: dict) -> None:
    """Show mined patterns from training data."""
    dm = art.get("data_mining") or _rebuild_data_mining_from_reference(art)
    if not dm:
        st.info("No data-mining summary available in artifact or fallback data.")
        return

    st.markdown("### Data Mining Insights")
    st.caption("Patterns below are mined from the training dataset (not only your single input).")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Frequent behavior patterns (support)")
        ps = dm.get("pattern_supports", {})
        if ps:
            df = pd.DataFrame(
                {
                    "pattern": list(ps.keys()),
                    "support_%": [round(v * 100, 1) for v in ps.values()],
                }
            ).sort_values("support_%", ascending=False)
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.caption("No pattern supports available.")
    with c2:
        st.markdown("#### Co-occurrence patterns")
        cs = dm.get("co_occurrence_supports", {})
        if cs:
            df = pd.DataFrame(
                {
                    "pattern": list(cs.keys()),
                    "support_%": [round(v * 100, 1) for v in cs.values()],
                }
            ).sort_values("support_%", ascending=False)
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.caption("No co-occurrence supports available.")

    st.markdown("#### Top feature correlations")
    corr_rows = dm.get("top_correlations", [])
    if corr_rows:
        corr_df = pd.DataFrame(corr_rows)
        corr_df["relationship"] = corr_df["feature_a"] + " ↔ " + corr_df["feature_b"]
        corr_df["abs_corr"] = corr_df["correlation"].abs()
        corr_df = corr_df.sort_values("abs_corr", ascending=False)
        st.dataframe(
            corr_df[["relationship", "correlation"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No correlations available.")

def main():
    st.set_page_config(
        page_title="Smart School Health Buddy",
        page_icon="🏫",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    inject_css()

    st.title("Smart School Health Buddy")
    st.caption("A fun wellness check for students — for awareness only, not a medical diagnosis.")

    if "q_table" not in st.session_state:
        st.session_state.q_table = {}
    if "goals_done" not in st.session_state:
        st.session_state.goals_done = {}
    if "last_bundle" not in st.session_state:
        st.session_state.last_bundle = None

    try:
        mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.is_file() else 0.0
        art = load_artifact(mtime)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    tab_assess, tab_charts, tab_school, tab_habits, tab_mining = st.tabs(
        [
            "Health check",
            "Charts & comparisons",
            "School stats",
            "Habit check-in",
            "Data mining",
        ]
    )

    with tab_assess:
        render_assessment_intro(st.session_state.last_bundle is not None)
        st.markdown("## Step 1 · Student questionnaire")
        inp = render_questionnaire(show_page_heading=False)

        if inp["run"]:
            row_df = row_from_user_inputs(inp)
            row = row_df.iloc[0]
            X = build_feature_matrix(row_df)
            mh = art["models"]["health"]
            mr = art["models"]["risk"]
            h_pred = int(mh.predict(X)[0])
            r_pred = int(mr.predict(X)[0])
            r_proba = mr.predict_proba(X)[0]
            deep_h_pred = None
            deep_r_pred = None
            if "deep_models" in art:
                dmh = art["deep_models"].get("health")
                dmr = art["deep_models"].get("risk")
                if dmh is not None:
                    deep_h_pred = int(dmh.predict(X)[0])
                if dmr is not None:
                    deep_r_pred = int(dmr.predict(X)[0])

            overall = overall_health_score_row(row)
            lifestyle = float(row["lifestyle_score"])
            mental = float(row["mental_score"])
            physical = float(row["physical_score"])

            plan = recommendation_plan(row_df.iloc[0], h_pred, r_pred)
            top3 = pick_top_factors(art["importances"], 3)

            peer_lines = []
            ref = art["reference_features"]
            for feat in [
                "sleep_duration",
                "stress_level",
                "physical_activity_level",
                "heart_rate",
                "screen_time",
                "water_intake",
            ]:
                if feat in ref:
                    p = percentile_rank(ref[feat], float(row[feat]))
                    peer_lines.append((feat, p))

            st.session_state.last_bundle = {
                "row_df": row_df,
                "row": row,
                "X": X,
                "h_pred": h_pred,
                "r_pred": r_pred,
                "r_proba": r_proba,
                "deep_h_pred": deep_h_pred,
                "deep_r_pred": deep_r_pred,
                "overall": overall,
                "lifestyle": lifestyle,
                "mental": mental,
                "physical": physical,
                "plan": plan,
                "top3": top3,
                "peer_lines": peer_lines,
                "inp": {k: v for k, v in inp.items() if k != "run"},
            }

        bundle = st.session_state.last_bundle
        st.divider()
        st.markdown("## Step 2 · Your results")
        if not bundle:
            st.info("**Nothing to show yet.** Fill in the form above and click **Check my health** — your summary will appear here.")
        else:
            render_results_panel(bundle)

    bundle = st.session_state.last_bundle

    with tab_charts:
        if not bundle:
            st.info("Run a check from **Health check** first — these charts use your last result.")
        else:
            row = bundle["row"]
            st.subheader("Charts")
            st.caption("Visuals use your **last** check. Change answers under **Health check** and run again.")
            c1, c2 = st.columns(2)
            with c1:
                st.pyplot(plot_gauge(bundle["overall"]), clear_figure=True)
            with c2:
                st.pyplot(plot_risk_pie(bundle["r_proba"]), clear_figure=True)

            st.subheader("Which numbers drove the model most?")
            st.pyplot(plot_importance(art["importances"]), clear_figure=True)
            st.markdown("**Top 3 signals:**")
            for name, val in bundle["top3"]:
                st.markdown(f"- **{name}** (relative weight {val:.3f})")

            keys = [
                "sleep_duration",
                "stress_level",
                "physical_activity_level",
                "heart_rate",
                "water_intake",
                "junk_food_intake",
                "screen_time",
            ]
            st.subheader("You vs dataset averages")
            means = {
                k: float(np.mean(art["reference_features"][k]))
                for k in keys
                if k in art["reference_features"]
            }
            common = [k for k in keys if k in means]
            if common:
                user_vals = {k: float(row[k]) for k in common}
                st.pyplot(plot_peer_bars(user_vals, means, common), clear_figure=True)
            st.markdown("**Percentiles (vs training sample)**")
            for feat, pct in bundle["peer_lines"]:
                st.markdown(f"- **{feat}** — you are near the **{pct:.0f}th** percentile")

    with tab_school:
        st.markdown("### Training data snapshot")
        st.caption("These numbers describe the **CSV used to train the models**, not your live school.")
        adm = art["admin_stats"]
        a1, a2, a3 = st.columns(3)
        with a1:
            st.metric("Share labeled at-risk (train)", f"{adm['pct_at_risk']:.1f}%")
        with a2:
            st.metric("Average wellness score (train)", f"{adm['avg_health_score']:.1f}")
        with a3:
            st.metric("Average sleep hours (train)", f"{adm['avg_sleep']:.1f}")
        st.markdown(
            f"- Average stress (train): **{adm['avg_stress']:.1f}** / 10  \n"
            f"- Share with low sleep (<6 h): **{adm['common_issue_sleep']:.1f}%**  \n"
            f"- Share with high stress (>7): **{adm['common_issue_stress']:.1f}%**  \n"
            f"- Share with low activity (<30 min): **{adm['common_issue_activity']:.1f}%**  \n"
        )

    with tab_habits:
        if not bundle:
            st.info("After you run an assessment, come back here to mark which suggestions feel realistic.")
        else:
            render_habit_checkin(bundle)

    with tab_mining:
        render_data_mining_tab(art)

    st.divider()
    st.markdown(
        "**Privacy:** this page keeps answers in RAM for this visit. For real student records, use **TLS** "
        "and **AES-256-GCM** (or school-approved tools) before storing anything."
    )
    st.caption(f"Dataset: {art.get('kaggle_url', '')}")


if __name__ == "__main__":
    main()
