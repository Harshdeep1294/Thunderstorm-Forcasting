"""Streamlit dashboard — Ahmedabad Thunderstorm Forecasting Research Prototype.

Integrates:
  - Original data exploration (Steps 1–2)
  - Multi-model comparison metrics from reports/model_comparison_metrics.json
  - Threshold-tuned results from reports/step4_threshold_analysis.json
  - SHAP feature importance from reports/shap/global_importance_all_models.csv
  - Single-hour SHAP explanations from reports/shap/examples_*.json

Run from the project root:
    streamlit run app/streamlit_app.py

IMPORTANT — RESEARCH PROTOTYPE NOTICE
--------------------------------------
This dashboard is for M.Tech research purposes only.
It is evaluated on historical NOAA GHCNh data for station INMU0020507 (Ahmedabad).
It is NOT operationally validated and must NOT be used for real-world weather alerts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thunderstorm import analysis, plots, quality, report             # noqa: E402
from thunderstorm.config import (                                      # noqa: E402
    DATA_RAW, DATA_PROCESSED, PRIMARY_DATASET, STUDY_START, TIMESTAMP,
    REPORTS,
)
from thunderstorm.data_loader import DataLoadError, load_weather_csv  # noqa: E402
from thunderstorm.future.predict import (                              # noqa: E402
    DEFAULT_MODELS,
    PredictionInputError,
    load_all_exported_models,
    predict_next_hour,
)

sys.path.insert(0, str(ROOT / "app"))
from predict_helpers import (                                          # noqa: E402
    build_dataset_history_window,
    build_manual_history_df,
    fetch_live_iem_window,
    plain_language_alert_level,
    sample_prediction_template_csv,
    fetch_live_open_meteo_window,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                        # noqa: E402

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Thunderstorm Forecasting — Ahmedabad Airport (M.Tech)",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🌩️ Ahmedabad Thunderstorm Forecasting")
st.caption(
    "M.Tech Research Project · Station INMU0020507 (VAAH) · NOAA GHCNh data 2020–2026 · "
    "1-hour-ahead thunderstorm probability forecasting using ML"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def show(fig):
    """Draw a Matplotlib figure, then close it so memory does not grow."""
    st.pyplot(fig)
    plt.close(fig)


def _load_json(path: Path) -> dict | list | None:
    """Load a JSON file gracefully; return None if missing."""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _load_csv(path: Path) -> pd.DataFrame | None:
    """Load a CSV gracefully; return None if missing."""
    try:
        return pd.read_csv(path)
    except Exception:
        return None


MODEL_DISPLAY = {
    "persistence": "Persistence (prior hour thunder)",
    "logistic_regression": "Logistic Regression (baseline)",
    "random_forest": "Random Forest",
    "svm_linear": "SVM (Linear)",
    "xgboost": "XGBoost",
    "naive_all_negative": "Naïve (all-negative)",
}

SEASON_ORDER = ["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"]

# ---------------------------------------------------------------------------
# Sidebar — data
# ---------------------------------------------------------------------------
st.sidebar.header("1. Data")
uploaded = st.sidebar.file_uploader("Upload a CSV", type=["csv"])

_named_datasets: list[tuple[str, Path]] = []
if PRIMARY_DATASET.exists():
    _named_datasets.append(
        (PRIMARY_DATASET.name + "  [default — processed, 2020–2026]", PRIMARY_DATASET)
    )
for _p in sorted(DATA_RAW.glob("*.csv")):
    _named_datasets.append((_p.name + "  [raw]", _p))

_dataset_labels = [label for label, _ in _named_datasets]
_dataset_paths  = {label: path for label, path in _named_datasets}

chosen_label = st.sidebar.selectbox(
    "Dataset",
    options=["(upload above)"] + _dataset_labels,
    index=1 if _named_datasets else 0,
)

@st.cache_data(show_spinner="Reading file…")
def _load(source):
    return load_weather_csv(source)


try:
    if uploaded is not None:
        df, info = _load(uploaded)
        label = uploaded.name
    elif chosen_label != "(upload above)" and chosen_label in _dataset_paths:
        chosen_path = _dataset_paths[chosen_label]
        df, info = _load(str(chosen_path))
        label = chosen_path.name
    elif PRIMARY_DATASET.exists():
        df, info = _load(str(PRIMARY_DATASET))
        label = PRIMARY_DATASET.name
        st.sidebar.success(f"Auto-loaded: {PRIMARY_DATASET.name}")
    else:
        st.info("Upload a weather CSV in the sidebar to begin.")
        st.stop()
except DataLoadError as exc:
    st.error(f"Could not load data: {exc}")
    st.stop()

if "SYNTHETIC" in str(info.get("data_source", "")).upper():
    st.error("SYNTHETIC DEMONSTRATION DATA — do not present as real results.")

st.sidebar.success(f"Loaded: {label}")
if info.get("data_source"):
    st.sidebar.caption(f"Source: {info['data_source']}")

st.sidebar.header("2. Period")
dmin, dmax = df[TIMESTAMP].min().date(), df[TIMESTAMP].max().date()
default_start = max(dmin, pd.Timestamp(STUDY_START).date())
rng = st.sidebar.date_input("Date range", (default_start, dmax), min_value=dmin, max_value=dmax)
st.sidebar.caption(f"Default starts at {STUDY_START}.")
if isinstance(rng, tuple) and len(rng) == 2:
    view = df[(df[TIMESTAMP].dt.date >= rng[0]) & (df[TIMESTAMP].dt.date <= rng[1])].reset_index(drop=True)
else:
    view = df
if view.empty:
    st.warning("No rows in the selected date range.")
    st.stop()

num_cols = [c for c in analysis.available(view) if c != "obs_count"]

# ---------------------------------------------------------------------------
# Main tabs
# ---------------------------------------------------------------------------
tabs = st.tabs([
    "📊 Overview",
    "❓ Missing values",
    "📈 Weather trends",
    "⛈️ Weather conditions",
    "🌩️ Pre-event profile",
    "🤖 Model comparison",
    "🎯 Threshold tuning",
    "🔍 SHAP explanations",
    "✅ Label readiness",
    "📋 Quality report",
    "🔮 Predict",
])

# ===========================================================================
# Tab 0 — Overview
# ===========================================================================
with tabs[0]:
    ov  = quality.overview(view)
    dup = quality.duplicate_report(view)
    iv  = quality.interval_report(view)
    c = st.columns(5)
    c[0].metric("Records", f"{ov['rows']:,}")
    c[1].metric("Columns", ov["columns"])
    c[2].metric("Start", str(ov["start"].date()))
    c[3].metric("End", str(ov["end"].date()))
    c[4].metric("Span (days)", f"{ov['span_days']:,}")
    c = st.columns(3)
    c[0].metric("Duplicate timestamps", dup["duplicate_timestamps"])
    c[1].metric("Typical time step", str(iv["expected_step"]))
    c[2].metric("Missing time steps", f"{iv['missing_steps_total']:,}")
    st.subheader("Sample records")
    st.dataframe(view.head(20))
    st.subheader("Coverage by year")
    st.caption("Years with only a few hours are UTC/IST edge effects.")
    st.dataframe(quality.coverage_by_year(view))
    show(plots.plot_coverage_by_year(view))
    st.subheader("Column mapping (raw → standard)")
    st.json(info["column_mapping"])
    st.subheader("Summary statistics")
    st.dataframe(quality.summary_stats(view))

# ===========================================================================
# Tab 1 — Missing values
# ===========================================================================
with tabs[1]:
    st.dataframe(quality.missing_table(view))
    st.caption(
        "Blank present_weather = no phenomenon recorded. "
        "Precipitation and wind gust are rarely in Indian METAR reports."
    )
    show(plots.plot_missing_bar(view))
    show(plots.plot_missing_heatmap(view))
    if len(iv["gaps"]):
        st.subheader("Largest timestamp gaps")
        st.dataframe(iv["gaps"].head(15))
    st.subheader("Plausibility range check (flagged, not altered)")
    st.dataframe(quality.range_check(view))

# ===========================================================================
# Tab 2 — Weather trends
# ===========================================================================
with tabs[2]:
    pick = st.multiselect("Variables", num_cols, default=[c for c in num_cols[:4]])
    res  = st.radio("Time resolution", ["Hourly", "Daily", "Monthly"], index=1, horizontal=True)
    code = {"Hourly": "h", "Daily": "D", "Monthly": "MS"}[res]
    if res == "Hourly" and len(view) > 24 * 120:
        st.caption("Large hourly range may be slow — consider Daily.")
    if pick:
        show(plots.plot_timeseries(view, pick, code))
        show(plots.plot_monthly_climatology(view, pick))
        show(plots.plot_diurnal(view, pick))
    else:
        st.info("Select at least one variable.")
    corr_cols = [c for c in num_cols if view[c].notna().mean() > 0.5]
    if len(corr_cols) > 1:
        show(plots.plot_correlation(view, corr_cols))

# ===========================================================================
# Tab 3 — Weather conditions
# ===========================================================================
with tabs[3]:
    st.warning(
        "'Thunder reported' means the present_weather code says TS* (thunderstorm). "
        "This is a **candidate label** extracted from METAR, not independently validated. "
        "Rain codes are NEVER assumed to equal thunderstorm."
    )
    wc, pw = analysis.weather_code_table(view), analysis.present_weather_code_table(view, 20)
    if wc.empty and pw.empty:
        st.info("No weather_code or present_weather column in this file.")
    if not pw.empty:
        st.subheader("Present-weather codes (individual codes)")
        st.dataframe(pw)
        show(plots.plot_present_weather_codes(view))
    if not wc.empty:
        st.subheader("Numeric weather codes (WMO)")
        st.dataframe(wc)
        show(plots.plot_weather_codes(view))
    n_ts = int(analysis.thunder_candidate_flag(view).sum())
    c = st.columns(2)
    c[0].metric("Thunder-reported hours (candidate)", f"{n_ts:,}")
    c[1].metric("Share of all hours", f"{n_ts / len(view) * 100:.2f}%")
    if n_ts:
        by = st.radio("Group thunder reports by", ["month", "hour", "season", "year"], horizontal=True)
        st.dataframe(analysis.thunder_by_period(view, by))
        show(plots.plot_thunder_by(view, by))
        if "present_weather" in view.columns:
            rv = analysis.rain_code_vs_thunder(view)
            st.subheader("Does rain mean thunderstorm?")
            st.write(
                f"Rain/drizzle hours: **{rv['rain_hours']:,}** | "
                f"Thunder hours: **{rv['thunder_hours']:,}** | "
                f"Rain hours also reporting thunder: **{rv['pct_rain_hours_with_thunder']}%** | "
                f"Thunder hours also reporting rain: **{rv['pct_thunder_hours_with_rain']}%**"
            )
            st.dataframe(rv["crosstab"])
            show(plots.plot_rain_vs_thunder(rv))
    else:
        st.info("No thunderstorm reports in this selection.")

# ===========================================================================
# Tab 4 — Pre-event profile
# ===========================================================================
with tabs[4]:
    st.write(
        "Average conditions in the hours **before** a thunderstorm report begins, "
        "compared with ordinary hours in the same months. "
        "Descriptive profile only — this is NOT a model."
    )
    pre = analysis.pre_event_profile(view)
    if pre.empty:
        st.info("No thunderstorm reports in this selection.")
    else:
        st.dataframe(pre)
        show(plots.plot_pre_event(view))

# ===========================================================================
# Tab 5 — Model comparison  (Step 3 results)
# ===========================================================================
with tabs[5]:
    st.subheader("Multi-Model Comparison — Test Set (2025–2026)")
    st.caption(
        "All metrics are computed on the **held-out test set only** (2025–2026). "
        "Thresholds were selected on the **validation set (2024)** and frozen before test evaluation. "
        "Numbers come from real model runs — not fabricated."
    )

    comp = _load_json(REPORTS / "model_comparison_metrics.json")
    if comp is None:
        st.warning("reports/model_comparison_metrics.json not found — run scripts/train_v2_pipeline.py first.")
    else:
        results = comp.get("results", {})
        rows = []
        for name, m in results.items():
            rows.append({
                "Model": MODEL_DISPLAY.get(name, name),
                "Precision": m.get("precision"),
                "Recall": m.get("recall"),
                "F1": m.get("f1"),
                "PR-AUC": m.get("pr_auc"),
                "False Alarms": m.get("false_alarms"),
                "Missed Events": m.get("missed_events"),
                "Val Threshold": m.get("val_threshold_used"),
            })
        df_comp = pd.DataFrame(rows)
        st.dataframe(df_comp.style.highlight_max(
            subset=["Precision", "Recall", "F1", "PR-AUC"],
            color="lightgreen", axis=0
        ).highlight_min(
            subset=["False Alarms", "Missed Events"],
            color="lightyellow", axis=0
        ), use_container_width=True)

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Split strategy:**")
            st.markdown(f"- Train: {comp.get('split_dates', {}).get('train_start','?')} – {comp.get('split_dates', {}).get('train_end','?')} ({comp.get('split_dates', {}).get('train_rows','?'):,} rows)")
            st.markdown(f"- Val:   {comp.get('split_dates', {}).get('val_start','?')} – {comp.get('split_dates', {}).get('val_end','?')} ({comp.get('split_dates', {}).get('val_rows','?'):,} rows)")
            st.markdown(f"- Test:  {comp.get('split_dates', {}).get('test_start','?')} – {comp.get('split_dates', {}).get('test_end','?')} ({comp.get('split_dates', {}).get('test_rows','?'):,} rows)")
        with col2:
            st.markdown("**Key caveats:**")
            for cav in comp.get("important_caveats", []):
                st.markdown(f"- {cav}")

        st.markdown("---")
        st.subheader("Precision–Recall Trade-off (bar chart)")
        df_plot = df_comp[df_comp["Model"] != MODEL_DISPLAY.get("naive_all_negative", "Naïve (all-negative)")].copy()
        bar_palette = ["#8172b3", "#4c72b0", "#dd8452", "#55a868", "#c44e52"]
        bar_colors = bar_palette[:len(df_plot)]
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, metric in zip(axes, ["Precision", "Recall", "F1"]):
            ax.bar(df_plot["Model"], df_plot[metric], color=bar_colors)
            ax.set_title(metric)
            ax.set_ylim(0, 1)
            ax.tick_params(axis="x", rotation=30)
            for i, v in enumerate(df_plot[metric]):
                ax.text(i, (v or 0) + 0.02, f"{v:.2f}", ha="center", fontsize=9)
        fig.suptitle("Test-set Precision / Recall / F1 by Model", fontsize=12)
        fig.tight_layout()
        show(fig)

        # Event-level metrics and 95% block-bootstrap CIs (if generated)
        ev_ci = _load_json(REPORTS / "step3_persistence_ci_events.json")
        if ev_ci is not None:
            st.markdown("---")
            st.subheader("Event-Level Evaluation & 95% Block-Bootstrap Confidence Intervals")
            st.caption(
                "A positive hit means correctly predicting thunder in the next hour (t+1h), "
                "using METAR-derived labels not yet independently validated against IMD or lightning data. "
                "Storm spells group consecutive positive target hours separated by <= 3 quiet hours."
            )
            ev_rows = []
            for m_key, m_data in ev_ci.get("results", {}).items():
                ev = m_data.get("event_level_strict", {})
                ci = m_data.get("bootstrap_95ci", {})
                f1_ci = ci.get("f1", {})
                ef1_ci = ci.get("event_f1", {})
                ev_rows.append({
                    "Model": MODEL_DISPLAY.get(m_key, m_key),
                    "Event Precision": ev.get("event_precision"),
                    "Event Recall": ev.get("event_recall"),
                    "Event F1": ev.get("event_f1"),
                    "Onset Hit Rate": ev.get("onset_hit_rate"),
                    "Event Hits / 67": f"{ev.get('event_hits', 0)} / {ev.get('n_events', 0)}",
                    "False-Alarm Episodes": ev.get("false_alarm_episodes"),
                    "Mean Offset (h)": ev.get("mean_detection_offset_hours"),
                    "Hour F1 (95% CI)": (
                        f"{f1_ci.get('point'):.3f} [{f1_ci.get('ci_low'):.3f}, {f1_ci.get('ci_high'):.3f}]"
                        if f1_ci.get("point") is not None else "N/A"
                    ),
                    "Event F1 (95% CI)": (
                        f"{ef1_ci.get('point'):.3f} [{ef1_ci.get('ci_low'):.3f}, {ef1_ci.get('ci_high'):.3f}]"
                        if ef1_ci.get("point") is not None else "N/A"
                    ),
                })
            st.dataframe(pd.DataFrame(ev_rows), use_container_width=True)

# ===========================================================================
# Tab 6 — Threshold tuning  (Step 4 results)
# ===========================================================================
with tabs[6]:
    st.subheader("Validation-Tuned Thresholds — Three Operating Points")
    st.caption(
        "Thresholds were chosen **strictly on the validation set (2024)**. "
        "The table below shows what happens on the test set at each operating point. "
        "PR-AUC is constant per model (independent of threshold)."
    )

    thr_data = _load_json(REPORTS / "step4_threshold_analysis.json")
    if thr_data is None:
        st.warning("reports/step4_threshold_analysis.json not found — run scripts/train_v2_pipeline.py first.")
    else:
        criterion_map = {
            "max_f1":        "Max F1 (balanced)",
            "recall_ge70":   "Recall ≥ 70 % (catch storms)",
            "precision_ge50": "Precision ≥ 50 % (reduce false alarms)",
        }
        criterion_sel = st.selectbox(
            "Operating point (threshold criterion)",
            options=list(criterion_map.keys()),
            format_func=lambda k: criterion_map[k],
        )

        rows_thr = []
        for name, model_data in thr_data.items():
            if not isinstance(model_data, dict):
                continue
            crit = model_data.get("thresholds", {}).get(criterion_sel, {})
            test_m = crit.get("test_metrics", {})
            rows_thr.append({
                "Model": MODEL_DISPLAY.get(name, name),
                "Val Threshold": round(crit.get("val_threshold", 0), 4),
                "Test Precision": test_m.get("precision"),
                "Test Recall":    test_m.get("recall"),
                "Test F1":        test_m.get("f1"),
                "Test PR-AUC":    test_m.get("pr_auc"),
                "False Alarms":   test_m.get("false_alarms"),
                "Missed Events":  test_m.get("missed_events"),
            })
        if rows_thr:
            st.dataframe(pd.DataFrame(rows_thr), use_container_width=True)
        else:
            st.info("No threshold data found for this criterion.")

        st.markdown("---")
        st.subheader("Seasonal Breakdown (max_f1 threshold, IMD seasons)")
        st.caption(
            "Winter = Dec–Feb | Pre-monsoon = Mar–May | "
            "Monsoon = Jun–Sep | Post-monsoon = Oct–Nov. "
            "Model v2 test split (50 features: Option A + 4 issue-time thunder features) "
            "spans 2025-01-01 to 2026-10-18 (12,224 hours; 199 positive hours: 91 in 2025, 108 in 2026)."
        )

        season_rows = []
        for name, model_data in thr_data.items():
            if not isinstance(model_data, dict):
                continue
            seasonal = model_data.get("thresholds", {}).get("max_f1", {}).get("seasonal_breakdown", {})
            for season, sm in seasonal.items():
                season_rows.append({
                    "Model": MODEL_DISPLAY.get(name, name),
                    "Season": season,
                    "Storm Events": sm.get("n_positive"),
                    "Precision": sm.get("precision"),
                    "Recall": sm.get("recall"),
                    "F1": sm.get("f1"),
                    "False Alarms": sm.get("false_alarms"),
                    "Missed": sm.get("missed_events"),
                })
        if season_rows:
            df_seas = pd.DataFrame(season_rows)
            model_sel = st.selectbox(
                "Filter by model",
                ["All models"] + list(MODEL_DISPLAY.values()),
            )
            if model_sel != "All models":
                df_seas = df_seas[df_seas["Model"] == model_sel]
            st.dataframe(df_seas, use_container_width=True)
        else:
            st.info("No seasonal breakdown data found.")

# ===========================================================================
# Tab 7 — SHAP explanations  (Step 5 results)
# ===========================================================================
with tabs[7]:
    st.subheader("SHAP Feature Importance — What Drives Thunderstorm Predictions?")
    st.info(
        "SHAP (SHapley Additive exPlanations) measures how much each meteorological or temporal "
        "feature pushed a prediction toward or away from a storm alert. "
        "**Higher mean |SHAP| = more influential on average.** "
        "Background data is from the training split only (no leakage)."
    )

    shap_csv = _load_csv(REPORTS / "shap" / "global_importance_all_models.csv")
    if shap_csv is None:
        st.warning("reports/shap/global_importance_all_models.csv not found — run scripts/train_v2_pipeline.py first.")
    else:
        model_cols = [c for c in shap_csv.columns if c != "feature"]
        col_rename = {c: MODEL_DISPLAY.get(c, c) for c in model_cols}
        shap_display = shap_csv.rename(columns=col_rename)
        shap_display["avg_importance"] = shap_display[list(col_rename.values())].mean(axis=1)
        shap_display = shap_display.sort_values("avg_importance", ascending=False).reset_index(drop=True)
        shap_display.insert(0, "rank", range(1, len(shap_display) + 1))

        top_n = st.slider(
            "Show top N features",
            min_value=5,
            max_value=max(5, len(shap_display)),
            value=min(15, len(shap_display)),
            step=5,
        )
        st.dataframe(shap_display.head(top_n), use_container_width=True)

        st.markdown("---")
        # Bar chart: top 15 features for a chosen model
        model_pick = st.selectbox(
            "Show SHAP ranking for model",
            options=model_cols,
            format_func=lambda c: MODEL_DISPLAY.get(c, c),
            key="shap_model_pick",
        )
        shap_model_data = _load_json(REPORTS / "shap" / f"global_importance_{model_pick}.json")
        if shap_model_data:
            top15 = shap_model_data["mean_abs_shap_ranking"][:15]
            feats = [x["feature"] for x in top15]
            vals  = [x["mean_abs_shap"] for x in top15]
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.barh(feats[::-1], vals[::-1], color="#4c72b0")
            ax.set_xlabel("Mean |SHAP value|")
            ax.set_title(
                f"Top 15 Features — {MODEL_DISPLAY.get(model_pick, model_pick)}\n"
                f"(Explainer: {shap_model_data.get('explainer_type','?')})"
            )
            fig.tight_layout()
            show(fig)
            if shap_model_data.get("shap_note"):
                st.caption(f"ℹ️ {shap_model_data['shap_note']}")
        else:
            st.info(f"No SHAP file for {model_pick}.")

        # ---- Single-hour examples ----
        st.markdown("---")
        st.subheader("Single-Hour Prediction Explanation (Real Examples from 2025–2026 Test Set)")
        st.caption(
            "Each example shows the top features and their SHAP contribution for a specific hour. "
            "Positive SHAP = pushed toward storm alert. Negative SHAP = pushed away from alert."
        )
        ex_model = st.selectbox(
            "Choose model for examples",
            options=model_cols,
            format_func=lambda c: MODEL_DISPLAY.get(c, c),
            key="shap_ex_model",
        )
        ex_type = st.radio(
            "Example type",
            ["correct_hit", "false_alarm", "missed_event"],
            format_func=lambda x: x.replace("_", " ").title(),
            horizontal=True,
        )
        ex_data = _load_json(REPORTS / "shap" / f"examples_{ex_model}.json")
        if ex_data:
            matched = [e for e in ex_data.get("examples", []) if e["example_type"] == ex_type]
            if matched:
                ex = matched[0]
                col1, col2, col3 = st.columns(3)
                col1.metric("Timestamp (IST)", ex["timestamp"][:16].replace("T", " "))
                col2.metric("True label", "⛈️ STORM" if ex["true_label"] == 1 else "☀️ No storm")
                col3.metric(
                    f"Predicted prob (thr={ex['threshold_used']})",
                    f"{ex['predicted_prob']:.4f}",
                    delta="✅ Alert" if ex["predicted_label"] == 1 else "❌ No alert",
                )
                contribs = ex["top8_shap_contributions"]
                df_ex = pd.DataFrame(contribs).rename(columns={
                    "feature": "Feature",
                    "shap_value": "SHAP contribution",
                    "feature_value": "Measured value",
                })
                # Color: green for positive push toward storm, red for push away
                def _color_shap(v):
                    return "color: green" if v > 0 else "color: red"

                st.dataframe(
                    df_ex.style.map(_color_shap, subset=["SHAP contribution"]),
                    use_container_width=True,
                )
                # Mini bar chart
                fig, ax = plt.subplots(figsize=(7, 3.5))
                colors = ["#2ca02c" if v > 0 else "#d62728" for v in df_ex["SHAP contribution"]]
                ax.barh(df_ex["Feature"][::-1], df_ex["SHAP contribution"][::-1], color=colors[::-1])
                ax.axvline(0, color="black", linewidth=0.8)
                ax.set_xlabel("SHAP contribution")
                ax.set_title(f"{ex_type.replace('_',' ').title()} · {ex['timestamp'][:16]}")
                fig.tight_layout()
                show(fig)
            else:
                st.info(f"No '{ex_type}' example for {MODEL_DISPLAY.get(ex_model, ex_model)}.")
        else:
            st.info(f"Example file not found for {ex_model}. Run scripts/shap_analysis.py first.")

# ===========================================================================
# Tab 8 — Label readiness
# ===========================================================================
with tabs[8]:
    st.write(
        "If the target is **'thunder reported within the next N hours'**, "
        "this is how many labelled and positive hours each horizon would have. "
        "Hours near data gaps are left unlabelled — never guessed. **No model is trained here.**"
    )
    if analysis.thunder_candidate_flag(view).any():
        st.dataframe(analysis.label_readiness(view))
    else:
        st.info("No thunderstorm reports in this selection.")

# ===========================================================================
# Tab 9 — Quality report
# ===========================================================================
with tabs[9]:
    rpt = report.build_report(view, info)
    md  = report.to_markdown(rpt)
    st.markdown(md)
    st.download_button("⬇️ Download report (Markdown)", md, file_name="data_quality_report.md")
    st.download_button(
        "⬇️ Download missing-value table (CSV)",
        rpt["missing"].to_csv(),
        file_name="missing_values.csv",
    )

# ===========================================================================
# Tab 10 — Interactive 1-Hour-Ahead Predict Tab (Model v2)
# ===========================================================================

@st.cache_resource(show_spinner="Loading exported Model v2 pipelines…")
def _cached_exported_models():
    return load_all_exported_models(models_dir=ROOT / "models")


def _render_prediction_results(res: dict, actual_outcome: dict | None = None) -> None:
    """Display structured 1-h-ahead predictions, persistence comparison, and SHAP."""
    st.markdown("---")
    h1, h2, h3 = st.columns(3)
    h1.metric("Forecast Issue Time (IST)", res["issue_time"][:16])
    h2.metric("Target Hour (IST — next 1 h)", res["predicted_target_hour"][:16])
    st.caption(
        f"Latest input: {res.get('latest_input_timestamp', 'unknown')} · "
        f"Source: {res.get('input_data_source', 'unknown')} · "
        f"History rows supplied: {res.get('n_history_hours_used', 'unknown')}"
    )

    pers = res["persistence_baseline"]
    h3.metric(
        "Persistence Baseline (thunder[t])",
        f"Alert: {pers['alert'].upper()}",
        delta="Prior hour had TS" if pers["prior_hour_thunder"] == 1 else "Prior hour clear",
    )

    if actual_outcome is not None:
        if actual_outcome["observed"]:
            actual_txt = "⛈️ THUNDER REPORTED" if actual_outcome["thunder"] == 1 else "☀️ No thunder"
            st.info(
                f"**Dataset Ground Truth at {actual_outcome['target_hour'][:16]} IST:** "
                f"{actual_txt}  |  METAR `present_weather`: `{actual_outcome['present_weather']}`"
            )
        else:
            st.warning(
                f"**Dataset Ground Truth at {actual_outcome['target_hour'][:16]} IST:** "
                f"Unobserved / outside dataset (`{actual_outcome['present_weather']}`)."
            )

    st.subheader("Per-Model Thunderstorm Probability & Validation Threshold Alerts")
    cols = st.columns(len(res["models"]))
    summary_rows = []
    for col_box, (m_name, m_out) in zip(cols, res["models"].items()):
        prob = float(m_out["probability"])
        alerts = m_out["alerts"]
        thr_map = {k: float(v["threshold"]) for k, v in alerts.items()}
        level = plain_language_alert_level(prob, thr_map)
        with col_box:
            st.markdown(f"**{MODEL_DISPLAY.get(m_name, m_name)}**")
            st.metric("Probability (1h ahead)", f"{prob:.1%}")
            st.progress(min(max(prob, 0.0), 1.0))
            st.caption(level)
            for crit in ("max_f1", "recall_ge70", "precision_ge50"):
                a = alerts[crit]
                icon = "🚨 YES" if a["decision"] == "yes" else "✅ no"
                st.write(f"`{crit}` ({a['threshold']:.3f}): **{icon}**")
        summary_rows.append({
            "Model": MODEL_DISPLAY.get(m_name, m_name),
            "Probability": round(prob, 4),
            "Alert Level": level,
            "max_f1": alerts["max_f1"]["decision"],
            "recall_ge70": alerts["recall_ge70"]["decision"],
            "precision_ge50": alerts["precision_ge50"]["decision"],
            "Persistence (thunder[t])": pers["alert"],
        })

    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)

    st.subheader("SHAP Feature Drivers for This Forecast")
    shap_model_sel = st.selectbox(
        "Inspect SHAP drivers for model",
        options=list(res["models"].keys()),
        format_func=lambda k: MODEL_DISPLAY.get(k, k),
        key="predict_shap_model_sel",
    )
    shap_info = res["models"][shap_model_sel]["shap_top_drivers"]
    if shap_info.get("available"):
        df_drivers = pd.DataFrame(shap_info["top_features"]).rename(columns={
            "feature": "Feature",
            "shap_value": "SHAP contribution",
            "feature_value": "Input value",
        })
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        bar_cols = ["#2ca02c" if v > 0 else "#d62728" for v in df_drivers["SHAP contribution"]]
        ax.barh(df_drivers["Feature"][::-1], df_drivers["SHAP contribution"][::-1], color=bar_cols[::-1])
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP contribution (green = ↑ storm risk, red = ↓ storm risk)")
        ax.set_title(
            f"Top Feature Drivers — {MODEL_DISPLAY.get(shap_model_sel, shap_model_sel)}\n"
            f"({shap_info.get('explainer', '')})"
        )
        fig.tight_layout()
        show(fig)
        st.dataframe(df_drivers, use_container_width=True)
        if shap_info.get("note"):
            st.caption(f"ℹ️ {shap_info['note']}")
    else:
        st.info(f"SHAP explanation unavailable: {shap_info.get('reason', 'unknown')}")


with tabs[10]:
    st.caption(
        "1-hour-ahead (`t + 1 h`) thunderstorm probability inference for station INMU0020507 "
        "(Ahmedabad Airport, VAAH) using pre-exported Model v2 pipelines."
    )

    try:
        _cached_exported_models()
    except FileNotFoundError as exc:
        st.warning(f"Exported Model v2 pipelines not found: {exc}")
        st.stop()

    mode = st.radio(
        "Select prediction input mode",
        [
            "Search a past hour (dataset)",
            "Manual entry form",
            "CSV upload (≥ 7 hourly rows)",
            "Optional live fetch (IEM ASOS/METAR)",
            "Experimental live feed (Open-Meteo forecast model)",
        ],
        horizontal=True,
    )

    if mode == "Search a past hour (dataset)":
        st.info(
            "HISTORICAL BACKTEST MODE: this uses an old timestamp from the selected dataset. "
            "It predicts the following hour as if you were at that historical time; it does NOT "
            "forecast today's weather. The actual next-hour observation is shown only when it exists."
        )
        st.caption(
            "Pick an IST date and hour from the loaded dataset. The preceding lookback window "
            "is fed to the model, and the observed t+1h outcome is shown separately for evaluation."
        )
        c1, c2 = st.columns(2)
        pick_date = c1.date_input(
            "Issue date (IST)", value=dmax, min_value=dmin, max_value=dmax,
            key="pred_ds_date",
        )
        # Only offer hours that actually exist for the selected date. The old
        # UI always defaulted to 18:00, although the bundled dataset's final
        # date currently ends at 09:00; this made the default future-prediction
        # action fail with a missing issue-hour.
        available_hours = sorted(
            df.loc[df[TIMESTAMP].dt.date == pick_date, TIMESTAMP].dt.hour.unique().tolist()
        )
        if not available_hours:
            st.warning("No observations are available for this date. Choose a date with data.")
        else:
            default_hour_index = len(available_hours) - 1
            pick_hour = c2.selectbox(
                "Issue hour (IST — available observations only)",
                options=available_hours,
                index=default_hour_index,
                format_func=lambda hour: f"{int(hour):02d}:00",
                key="pred_ds_hour",
            )
            st.caption(
                f"Available observations on this date: {available_hours[0]:02d}:00–"
                f"{available_hours[-1]:02d}:00. The latest available hour is selected by default."
            )
            if st.button("Run 1-h historical prediction", type="primary", key="btn_pred_ds"):
                issue_ts = pd.Timestamp(pick_date) + pd.Timedelta(hours=int(pick_hour))
                win_df, actual = build_dataset_history_window(df, issue_ts, lookback_hours=192)
                try:
                    res = predict_next_hour(
                        win_df, issue_time=issue_ts, models_dir=ROOT / "models", include_shap=True
                    )
                    st.session_state["predict_tab_result"] = (res, actual)
                except PredictionInputError as exc:
                    st.error(f"Prediction could not run: {exc}")
                except Exception as exc:
                    st.error(f"Prediction failed ({type(exc).__name__}): {exc}")
                    st.caption("Check the prediction diagnostics in scripts/check_prediction.py. "
                               "For a current forecast, use the Open-Meteo input mode instead of historical mode.")

    elif mode == "Manual entry form":
        st.caption(
            "Enter IST date/time, current/recent thunder state, and surface weather readings at "
            "`Now (0 h)`, `1 h ago`, `3 h ago`, and `6 h ago`. Unentered intermediate hours (`2, 4, 5 h ago`) "
            "stay `NaN` rather than being fabricated as observed."
        )
        with st.form("manual_predict_form"):
            mc1, mc2, mc3 = st.columns(3)
            m_date = mc1.date_input("Issue date (IST)", value=dmax, key="man_date")
            m_hour = mc2.number_input("Issue hour (IST, 0–23)", min_value=0, max_value=23, value=18, step=1, key="man_hr")
            m_th_now = mc3.selectbox("Thunder right now (t)?", ["No", "Yes"], key="man_th_now") == "Yes"

            tc1, tc2, tc3 = st.columns(3)
            m_th_1h = tc1.selectbox("Thunder 1 h ago (t-1h)?", ["No", "Yes"], key="man_th_1h") == "Yes"
            m_th_3h = tc2.selectbox("Thunder 3 h ago (t-3h)?", ["No", "Yes"], key="man_th_3h") == "Yes"
            default_hrs = 0 if m_th_now else (1 if m_th_1h else (3 if m_th_3h else 168))
            m_hrs_since = tc3.number_input(
                "Hours since last thunder (0–168 h)",
                min_value=0, max_value=168, value=int(default_hrs), step=1, key="man_hrs_since",
            )

            defaults_anchor = {
                0: (30.0, 24.0, 70.0, 1003.5, 42.0, 260.0),
                1: (34.0, 23.5, 54.0, 1002.5, 28.0, 250.0),
                3: (37.0, 22.5, 43.0, 1002.5, 18.0, 230.0),
                6: (38.0, 21.0, 37.0, 1004.0, 12.0, 210.0),
            }
            anchors: dict[int, dict[str, float]] = {}
            for offset_h in (0, 1, 3, 6):
                lbl = "Now (0 h)" if offset_h == 0 else f"{offset_h} h ago"
                st.markdown(f"**{lbl}**")
                ac = st.columns(6)
                dt, dd, dh, dp, dw, dwd = defaults_anchor[offset_h]
                anchors[offset_h] = {
                    "temperature_c":      ac[0].number_input("Temp (°C)", -5.0, 55.0, dt, 0.5, key=f"m_t_{offset_h}"),
                    "dew_point_c":        ac[1].number_input("Dew pt (°C)", -20.0, 40.0, dd, 0.5, key=f"m_d_{offset_h}"),
                    "humidity_pct":       ac[2].number_input("RH (%)", 0.0, 100.0, dh, 1.0, key=f"m_h_{offset_h}"),
                    "pressure_hpa":       ac[3].number_input("Pressure (hPa)", 850.0, 1100.0, dp, 0.5, key=f"m_p_{offset_h}"),
                    "wind_speed_kmh":     ac[4].number_input("Wind (km/h)", 0.0, 250.0, dw, 1.0, key=f"m_ws_{offset_h}"),
                    "wind_direction_deg": ac[5].number_input("Dir (°)", 0.0, 360.0, dwd, 5.0, key=f"m_wd_{offset_h}"),
                }
            submitted_man = st.form_submit_button("Predict next hour (manual entry)", type="primary")
            if submitted_man:
                issue_ts = pd.Timestamp(m_date) + pd.Timedelta(hours=int(m_hour))
                man_df = build_manual_history_df(
                    issue_ts, anchors,
                    thunder_now=m_th_now, thunder_lag1h=m_th_1h, thunder_lag3h=m_th_3h,
                )
                try:
                    res = predict_next_hour(
                        man_df,
                        issue_time=issue_ts,
                        models_dir=ROOT / "models",
                        include_shap=True,
                        require_contiguous_7h_thunder=False,
                        override_hours_since_last_thunder=float(m_hrs_since),
                    )
                    st.session_state["predict_tab_result"] = (res, None)
                except Exception as exc:
                    st.error(f"Manual prediction failed ({type(exc).__name__}): {exc}")
                    st.caption("Confirm all six weather readings are within the displayed ranges and retry.")

    elif mode == "CSV upload (≥ 7 hourly rows)":
        st.caption("Upload a weather CSV containing at least 7 consecutive hourly rows (IST).")
        st.download_button(
            "⬇️ Download sample template CSV (7 hourly rows)",
            sample_prediction_template_csv(),
            file_name="thunderstorm_predict_template.csv",
            mime="text/csv",
        )
        up_csv = st.file_uploader("Upload hourly window CSV", type=["csv"], key="pred_csv_up")
        if up_csv is not None and st.button("Run 1-h prediction on uploaded CSV", type="primary", key="btn_pred_csv"):
            try:
                up_df, _ = load_weather_csv(up_csv)
                res = predict_next_hour(up_df, models_dir=ROOT / "models", include_shap=True)
                st.session_state["predict_tab_result"] = (res, None)
            except Exception as exc:
                st.error(f"Could not predict from uploaded CSV ({type(exc).__name__}): {exc}")

    elif mode == "Optional live fetch (IEM ASOS/METAR)":
        st.warning(
            "This is a current-input experiment, not an official weather forecast. IEM may have "
            "missing observations or reporting delays. The model was trained on NOAA station data "
            "and has not been validated on this live feed."
        )
        st.caption(
            "Fetches recent VAAH airport METAR/ASOS observations and estimates the next-hour "
            "thunderstorm probability. Requires internet access and sufficiently complete hourly data."
        )
        hrs_back = st.slider("Hours to fetch", min_value=12, max_value=192, value=48, step=12, key="live_hrs_back")
        if st.button("Fetch latest VAAH METAR & predict", type="primary", key="btn_pred_live"):
            try:
                with st.spinner("Contacting IEM ASOS/METAR feed…"):
                    live_df = fetch_live_iem_window(hours_back=int(hrs_back))
                st.success(f"Fetched {len(live_df)} hourly rows ending {live_df['timestamp'].max()}.")
                res = predict_next_hour(live_df, models_dir=ROOT / "models", include_shap=True)
                st.session_state["predict_tab_result"] = (res, None)
            except Exception as exc:
                st.error(f"IEM live prediction failed ({type(exc).__name__}): {exc}")
                st.caption("Common causes: no complete 7-hour observation window, missing METAR fields, "
                           "network timeout, or unavailable VAAH reports. Try Open-Meteo experimental mode.")

    else:  # Experimental Open-Meteo model-based weather input
        st.warning(
            "EXPERIMENTAL CURRENT FORECAST INPUT: Open-Meteo supplies gridded numerical-weather-model "
            "values, not VAAH station observations. The classifier was trained on NOAA/METAR station "
            "data, so this has domain shift and must not be treated as an official or validated warning."
        )
        if st.button("Fetch Open-Meteo hourly data & predict", type="primary", key="btn_pred_open_meteo"):
            try:
                with st.spinner("Fetching recent Ahmedabad hourly forecast-model data…"):
                    meteo_df = fetch_live_open_meteo_window(hours_back=192)
                st.success(
                    f"Fetched {len(meteo_df)} completed hourly rows through "
                    f"{meteo_df[TIMESTAMP].max()} IST."
                )
                res = predict_next_hour(
                    meteo_df, models_dir=ROOT / "models", include_shap=True
                )
                st.session_state["predict_tab_result"] = (res, None)
            except Exception as exc:
                st.error(f"Open-Meteo prediction failed ({type(exc).__name__}): {exc}")
                st.caption("Common causes: internet/API unavailable, incomplete hourly weather variables, "
                           "or missing observations in the required 7-hour input window.")

    if "predict_tab_result" in st.session_state:
        saved_res, saved_actual = st.session_state["predict_tab_result"]
        _render_prediction_results(saved_res, actual_outcome=saved_actual)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.caption(
    "M.Tech Research Project · Station INMU0020507 (Ahmedabad Airport, VAAH) · "
    "NOAA GHCNh historical data (2020–2026)"
)
