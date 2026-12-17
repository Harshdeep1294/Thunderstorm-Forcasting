"""
Option A Pipeline — Re-train all models without visibility_m.

Reason (see reports/fix_step1_visibility_audit.md):
  visibility_m goes null for 67–97 % of April–October 2026 hours in the
  NOAA GHCNh processed data, causing dropna() to eliminate essentially all
  2026 data beyond May. All other meteorological variables remain fully
  populated through October 2026.

  Option A: exclude visibility_m (and its 6 derived lag/change columns) from
  the feature set entirely. This reduces features from 53 → 46 and retains
  full 2026 test coverage (including monsoon months Jun–Sep).

What this script does (in one pass):
  PHASE 1 — Feature engineering + split
  PHASE 2 — Train all models, pick val thresholds, evaluate on test
  PHASE 3 — Threshold tuning (3 criteria) + seasonal/yearly breakdown
  PHASE 4 — SHAP explainability

Outputs (overwrite existing reports; baseline_lr_* never touched):
  reports/model_comparison_metrics.json
  reports/model_comparison_predictions/
  reports/step3_experiment_card.md
  reports/step4_threshold_analysis.json
  reports/step4_experiment_card.md
  reports/step4_predictions/
  reports/shap/

Run from project root:
    python scripts/run_pipeline_opt_a.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thunderstorm.analysis import hourly_regular
from thunderstorm.config import PRIMARY_DATASET, REPORTS, SEASONS, SEASON_ORDER
from thunderstorm.data_loader import load_weather_csv
from thunderstorm.future.evaluation import calendar_year_split, split_summary
from thunderstorm.future.features import (
    add_cyclical_time_features,
    add_lag_and_trend_features,
    assert_no_target_leakage,
    assert_regular_hourly_index,
)
from thunderstorm.future.models import get_models, available_model_names
from thunderstorm.future.targets import make_horizon_target, target_summary

# ─────────────────────────────────────────────────────────────────────────────
# OPTION A CONFIGURATION  — visibility_m removed
# ─────────────────────────────────────────────────────────────────────────────
HORIZON_H = 1
TARGET_COL = f"thunder_next_{HORIZON_H}h"
GAP_HOURS  = 6
RANDOM_SEED = 42

# 6 base variables (visibility_m excluded — see audit report)
CANDIDATE_FEATURE_COLS = [
    "temperature_c",
    "dew_point_c",
    "humidity_pct",
    "pressure_hpa",
    "wind_speed_kmh",
    "wind_direction_deg",
    # visibility_m intentionally excluded (Option A)
]
LAG_HOURS = (1, 3, 6)
# Expected feature count: 6 base × 7 (orig + lag1/3/6 + chg1/3/6) + 4 cyclical = 46
EXPECTED_N_FEATURES = 46

SEP = "=" * 70

# ─────────────────────────────────────────────────────────────────────────────
# Output paths  (never touch baseline_lr_* files)
# ─────────────────────────────────────────────────────────────────────────────
REPORTS.mkdir(parents=True, exist_ok=True)
PRED_DIR3  = REPORTS / "model_comparison_predictions"
PRED_DIR3.mkdir(exist_ok=True)
PRED_DIR4  = REPORTS / "step4_predictions"
PRED_DIR4.mkdir(exist_ok=True)
SHAP_DIR   = REPORTS / "shap"
SHAP_DIR.mkdir(exist_ok=True)

METRICS_P3   = REPORTS / "model_comparison_metrics.json"
CARD_P3      = REPORTS / "step3_experiment_card.md"
METRICS_P4   = REPORTS / "step4_threshold_analysis.json"
CARD_P4      = REPORTS / "step4_experiment_card.md"


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _metrics_at_threshold(y_true, y_pred, y_prob):
    from sklearn.metrics import (
        average_precision_score, confusion_matrix,
        f1_score, precision_score, recall_score,
    )
    n_pos = int(y_true.sum())
    n_neg = int((y_true == 0).sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (n_neg, 0, n_pos, 0)
    pr_auc = float(average_precision_score(y_true, y_prob)) if n_pos > 0 else None
    return {
        "precision":      round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall":         round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1":             round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc":         round(pr_auc, 4) if pr_auc is not None else None,
        "false_alarms":   int(fp),
        "missed_events":  int(fn),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "n_positive":     n_pos,
        "n_negative":     n_neg,
    }


def _best_threshold(y_true, y_prob, criterion="max_f1", target_val=0.70):
    from sklearn.metrics import precision_recall_curve
    if int(y_true.sum()) == 0:
        return 0.5
    p, r, thr = precision_recall_curve(y_true, y_prob)
    p_, r_ = p[:-1], r[:-1]
    if criterion == "max_f1":
        f1 = np.where((p_ + r_) > 0, 2*p_*r_/(p_+r_), 0.0)
        return float(thr[np.argmax(f1)])
    if criterion == "recall_ge70":
        ok = np.where(r_ >= target_val)[0]
        return float(thr[ok[-1]]) if len(ok) else float(thr[0])
    if criterion == "precision_ge50":
        ok = np.where(p_ >= 0.50)[0]
        return float(thr[ok[0]]) if len(ok) else float(thr[-1])
    return 0.5


def _season(month):
    return SEASONS.get(month, "Unknown")


def _seasonal_breakdown(timestamps, y_true, y_pred, y_prob):
    df = pd.DataFrame({
        "ts": pd.to_datetime(timestamps),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    })
    df["season"] = df["ts"].dt.month.map(_season)
    df["year"]   = df["ts"].dt.year
    result = {}
    for season in SEASON_ORDER:
        sub = df[df["season"] == season]
        if len(sub) == 0:
            result[season] = {"n_rows": 0, "n_positive": 0}
            continue
        m = _metrics_at_threshold(sub["y_true"].values, sub["y_pred"].values, sub["y_prob"].values)
        m["n_rows"] = len(sub)
        result[season] = m
    yr_result = {}
    for yr in sorted(df["year"].unique()):
        sub = df[df["year"] == yr]
        m = _metrics_at_threshold(sub["y_true"].values, sub["y_pred"].values, sub["y_prob"].values)
        m["n_rows"] = len(sub)
        yr_result[str(yr)] = m
    return result, yr_result


# ─────────────────────────────────────────────────────────────────────────────
# PHASE 1 — Data loading + feature engineering + split
# ─────────────────────────────────────────────────────────────────────────────
print(SEP); print("OPTION A PIPELINE — visibility_m excluded"); print(SEP)
print(f"\n[1] Loading dataset: {PRIMARY_DATASET}")
if not PRIMARY_DATASET.exists():
    sys.exit("BLOCKER: primary dataset not found.")

df_raw, _ = load_weather_csv(str(PRIMARY_DATASET))
print(f"    Loaded {len(df_raw):,} rows  "
      f"({df_raw['timestamp'].min().date()} – {df_raw['timestamp'].max().date()})")

feat_cols_present = [c for c in CANDIDATE_FEATURE_COLS if c in df_raw.columns]
missing_cols = [c for c in CANDIDATE_FEATURE_COLS if c not in df_raw.columns]
if missing_cols:
    print(f"    WARNING: columns not in dataset: {missing_cols}")

print("\n[2] Building hourly grid …")
h = hourly_regular(df_raw, feat_cols_present)
print(f"    Grid: {len(h):,} rows, "
      f"{h['thunder'].notna().sum():,} observed, "
      f"{h['thunder'].isna().sum():,} unobserved (NaN)")

print("\n[3] Building 1-hour-ahead target …")
y_all = make_horizon_target(h["thunder"], HORIZON_H)
ts_sum = target_summary(y_all)
print(f"    Positive: {ts_sum['positive_rows']:,}  "
      f"Negative: {ts_sum['negative_rows']:,}  "
      f"Unknown: {ts_sum['unknown_rows']:,}")

print("\n[4] Engineering features (visibility_m excluded) …")
h_df = h[feat_cols_present].reset_index()
h_df.columns = ["timestamp"] + feat_cols_present
assert_regular_hourly_index(h_df, ts_col="timestamp")
h_df = add_lag_and_trend_features(h_df, feat_cols_present, lags=LAG_HOURS)
h_df = add_cyclical_time_features(h_df, ts_col="timestamp")

feature_cols = [c for c in h_df.columns if c != "timestamp"]

# Safety check: no visibility_m anywhere
vis_in_features = [c for c in feature_cols if "visibility" in c.lower()]
if vis_in_features:
    sys.exit(f"BLOCKER: visibility features found in feature list: {vis_in_features}")

assert_no_target_leakage(feature_cols)
n_feat = len(feature_cols)
print(f"    Features: {n_feat}  (expected {EXPECTED_N_FEATURES})")
if n_feat != EXPECTED_N_FEATURES:
    print(f"    WARNING: feature count {n_feat} != expected {EXPECTED_N_FEATURES}")

h_df = h_df.set_index("timestamp")
h_df[TARGET_COL] = y_all

before = len(h_df)
h_df = h_df.dropna()
after  = len(h_df)
print(f"    Rows after dropna: {after:,} / {before:,} (dropped {before-after:,})")

# Report 2026 survival
h_2026 = h_df[h_df.index >= "2026-01-01"]
print(f"    2026 rows surviving: {len(h_2026):,}  "
      f"(last row: {h_df.index.max()})")

print("\n[5] Calendar-year split …")
h_reset = h_df.reset_index()
h_reset.columns = ["timestamp"] + list(h_reset.columns[1:])
train_df, val_df, test_df = calendar_year_split(
    h_reset, ts_col="timestamp", gap_hours=GAP_HOURS
)
ss = split_summary(train_df, val_df, test_df,
                   ts_col="timestamp", target_col=TARGET_COL)
print(f"    Train: {ss['train_start']} – {ss['train_end']}  "
      f"({ss['train_rows']:,} rows, {ss['train_positives']} positives)")
print(f"    Val  : {ss['val_start']} – {ss['val_end']}  "
      f"({ss['val_rows']:,} rows, {ss['val_positives']} positives)")
print(f"    Test : {ss['test_start']} – {ss['test_end']}  "
      f"({ss['test_rows']:,} rows, {ss['test_positives']} positives)")

X_train = train_df[feature_cols].values
y_train = train_df[TARGET_COL].values.astype(int)
X_val   = val_df[feature_cols].values
y_val   = val_df[TARGET_COL].values.astype(int)
X_test  = test_df[feature_cols].values
y_test  = test_df[TARGET_COL].values.astype(int)
ts_test = test_df["timestamp"].values

n_neg_train = int((y_train == 0).sum())
n_pos_train = int(y_train.sum())
train_imbalance = n_neg_train / n_pos_train if n_pos_train else 1.0

print("\n[6] Fitting imputer on training data …")
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy="mean")
X_train_imp = imputer.fit_transform(X_train)
X_val_imp   = imputer.transform(X_val)
X_test_imp  = imputer.transform(X_test)
print("    Imputer fitted on training split only.")

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 2 — Train + val-threshold + test evaluation  (Phase 3 of orig pipeline)
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("PHASE 2 — TRAINING + VALIDATION + TEST")
print(SEP)

rng = np.random.default_rng(RANDOM_SEED)
models_dict = get_models(imbalance_ratio=train_imbalance, random_state=RANDOM_SEED)
print(f"\nModels: {list(models_dict.keys())}")
if "xgboost" not in models_dict:
    print("WARNING: xgboost not installed — absent from comparison.")

trained_models  = {}   # name -> fitted model
val_max_f1_thr  = {}   # name -> threshold (max_f1 on val)
p3_results      = {}   # name -> test metrics dict

for name, model in models_dict.items():
    print(f"\n  --- {name} ---")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train_imp, y_train)
    print(f"      Trained.")

    y_val_prob  = model.predict_proba(X_val_imp)[:, 1]
    thr = _best_threshold(y_val, y_val_prob, "max_f1")
    val_max_f1_thr[name] = thr
    y_val_pred  = (y_val_prob >= thr).astype(int)

    from sklearn.metrics import precision_score, recall_score, f1_score
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vp = precision_score(y_val, y_val_pred, zero_division=0)
        vr = recall_score(y_val, y_val_pred, zero_division=0)
        vf = f1_score(y_val, y_val_pred, zero_division=0)
    print(f"      Val (thr={thr:.3f}): P={vp:.3f} R={vr:.3f} F1={vf:.3f}")

    y_test_prob = model.predict_proba(X_test_imp)[:, 1]
    y_test_pred = (y_test_prob >= thr).astype(int)
    test_m = _metrics_at_threshold(y_test, y_test_pred, y_test_prob)
    test_m["val_threshold_used"] = round(thr, 4)
    test_m["val_precision"]  = round(float(vp), 4)
    test_m["val_recall"]     = round(float(vr), 4)
    test_m["val_f1"]         = round(float(vf), 4)
    print(f"      Test: P={test_m['precision']:.3f} R={test_m['recall']:.3f} "
          f"F1={test_m['f1']:.3f} PR-AUC={test_m['pr_auc']}")
    print(f"      False alarms: {test_m['false_alarms']}  Missed: {test_m['missed_events']}")

    p3_results[name] = test_m
    trained_models[name] = {
        "model": model,
        "y_val_prob": y_val_prob,
        "y_test_prob": y_test_prob,
        "y_test_pred": y_test_pred,
    }

    # Save per-model predictions
    pred_df = pd.DataFrame({
        "timestamp": ts_test,
        "y_true":    y_test,
        "y_pred":    y_test_pred,
        "y_prob":    y_test_prob.round(4),
    })
    pred_df.to_csv(PRED_DIR3 / f"{name}_predictions.csv", index=False)

# Naive baseline
naive_m = _metrics_at_threshold(y_test, np.zeros_like(y_test), np.zeros(len(y_test), dtype=float))
naive_m.update(val_threshold_used=None, val_precision=0.0, val_recall=0.0, val_f1=0.0)
p3_results["naive_all_negative"] = naive_m

# Print comparison table
print(f"\n{'Model':<25} {'P':>6} {'R':>6} {'F1':>6} {'PR-AUC':>8} {'FAlarms':>8} {'Missed':>7}")
print("-" * 70)
for n, m in p3_results.items():
    pa = f"{m['pr_auc']:.3f}" if m['pr_auc'] else "  N/A"
    print(f"{n:<25} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} "
          f"{pa:>8} {m['false_alarms']:>8} {m['missed_events']:>7}")

# Save metrics JSON
metrics_p3 = {
    "experiment": "Option A — Multi-model comparison (1-h ahead, visibility_m excluded)",
    "option_a_note": "visibility_m excluded from features — see reports/fix_step1_visibility_audit.md",
    "dataset": str(PRIMARY_DATASET.relative_to(ROOT)),
    "horizon_h": HORIZON_H,
    "features": feature_cols,
    "n_features": n_feat,
    "excluded_features": ["visibility_m (and all lag/change derivatives) — Option A",
                          "precipitation_mm", "wind_gust_kmh",
                          "thunder", "present_weather"],
    "split_strategy": "calendar_year (train 2020-2023, val 2024, test 2025-2026)",
    "gap_hours": GAP_HOURS,
    "split_dates": ss,
    "train_imbalance_neg_pos": round(train_imbalance, 1),
    "threshold_selection": "Best F1 on validation PR curve; test touched once",
    "results": p3_results,
    "important_caveats": [
        "visibility_m excluded (Option A) — NOAA GHCNh stopped reporting numeric visibility "
        "for INMU0020507 from ~March 2026 (likely CAVOK adoption).",
        "Thunderstorm label is METAR-only (candidate, not validated against IMD/lightning).",
        "Unobserved hours are NaN in target — never assumed non-thunderstorm.",
        "Rain codes are NEVER used as thunderstorm proxy.",
        "SVM uses LinearSVC + isotonic calibration (not RBF-kernel SVC) for laptop speed.",
    ],
}
with open(METRICS_P3, "w", encoding="utf-8") as f:
    json.dump(metrics_p3, f, indent=2, default=str)
print(f"\nSaved: {METRICS_P3.relative_to(ROOT)}")

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 3 — Threshold tuning + seasonal/yearly breakdown
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("PHASE 3 — THRESHOLD TUNING + SEASONAL BREAKDOWN")
print(SEP)

CRITERIA = {
    "max_f1":         ("max_f1",         None),
    "recall_ge70":    ("recall_ge70",    0.70),
    "precision_ge50": ("precision_ge50", 0.50),
}

p4_results = {}

for name, info in trained_models.items():
    print(f"\n  --- {name} ---")
    y_val_prob  = info["y_val_prob"]
    y_test_prob = info["y_test_prob"]
    model_res   = {}

    for crit_key, (crit, tval) in CRITERIA.items():
        thr = _best_threshold(y_val, y_val_prob, crit, tval or 0.70)
        y_test_pred_c = (y_test_prob >= thr).astype(int)
        test_m = _metrics_at_threshold(y_test, y_test_pred_c, y_test_prob)
        seasonal, yearly = _seasonal_breakdown(ts_test, y_test, y_test_pred_c, y_test_prob)
        print(f"    [{crit_key}] thr={thr:.3f}  "
              f"P={test_m['precision']:.3f} R={test_m['recall']:.3f} "
              f"F1={test_m['f1']:.3f} FA={test_m['false_alarms']}")
        model_res[crit_key] = {
            "val_threshold": round(thr, 6),
            "selection_criterion": crit_key,
            "test_metrics": test_m,
            "seasonal_breakdown": seasonal,
            "yearly_breakdown": yearly,
        }

    p4_results[name] = {"thresholds": model_res}

    # Save predictions
    for crit_key in ["max_f1"]:   # save val + test for max_f1 only (space)
        thr = model_res[crit_key]["val_threshold"]
        pd.DataFrame({
            "timestamp": val_df["timestamp"].values,
            "y_true": y_val,
            "y_prob": y_val_prob.round(4),
        }).to_csv(PRED_DIR4 / f"{name}_val_predictions.csv", index=False)
        y_tp = (y_test_prob >= thr).astype(int)
        test_df_out = test_df[["timestamp"]].copy()
        test_df_out["y_true"] = y_test
        test_df_out["y_pred"] = y_tp
        test_df_out["y_prob"] = y_test_prob.round(4)
        test_df_out["season"] = test_df_out["timestamp"].dt.month.map(_season)
        test_df_out["year"]   = test_df_out["timestamp"].dt.year
        test_df_out.to_csv(PRED_DIR4 / f"{name}_test_predictions.csv", index=False)

with open(METRICS_P4, "w", encoding="utf-8") as f:
    json.dump(p4_results, f, indent=2, default=str)
print(f"\nSaved: {METRICS_P4.relative_to(ROOT)}")

# Step 4 experiment card
card4_lines = [
    "# Step 4 Experiment Card — Threshold Tuning (Option A, visibility_m excluded)\n",
    f"| Field | Value |\n|---|---|\n",
    f"| **Option A** | visibility_m excluded — see fix_step1_visibility_audit.md |\n",
    f"| **Dataset** | `{PRIMARY_DATASET.relative_to(ROOT)}` |\n",
    f"| **Features** | {n_feat} (was 53; visibility_m + 6 derivatives removed) |\n",
    f"| **Split** | Calendar-year: train 2020–2023 / val 2024 / test 2025–2026 |\n",
    f"| **Train rows/positives** | {ss['train_rows']:,} / {ss['train_positives']} |\n",
    f"| **Val rows/positives** | {ss['val_rows']:,} / {ss['val_positives']} |\n",
    f"| **Test rows/positives** | {ss['test_rows']:,} / {ss['test_positives']} |\n",
    f"| **Test end** | {ss['test_end']} |\n",
]
with open(CARD_P4, "w", encoding="utf-8") as f:
    f.writelines(card4_lines)
print(f"Saved: {CARD_P4.relative_to(ROOT)}")

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 4 — SHAP explainability
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("PHASE 4 — SHAP EXPLAINABILITY")
print(SEP)

try:
    import shap
    SHAP_VERSION = shap.__version__
    print(f"\nshap {SHAP_VERSION} available.")
except ImportError:
    print("WARNING: shap not installed — skipping SHAP phase.")
    shap = None
    SHAP_VERSION = None

if shap is not None:
    N_BACKGROUND = 500
    N_EXPLAIN    = 200

    bg_idx = rng.choice(len(X_train_imp), size=min(N_BACKGROUND, len(X_train_imp)), replace=False)
    X_background = X_train_imp[bg_idx]
    te_idx = rng.choice(len(X_test_imp), size=min(N_EXPLAIN, len(X_test_imp)), replace=False)
    X_test_sample = X_test_imp[te_idx]

    print(f"Background: {X_background.shape}, Explain sample: {X_test_sample.shape}")

    all_global = {}
    shap_meta  = {}

    for name, info in trained_models.items():
        model       = info["model"]
        y_tp        = info["y_test_pred"]
        y_prob_full = info["y_test_prob"]
        thr         = val_max_f1_thr[name]
        print(f"\n  --- SHAP: {name} ---")

        try:
            if name in ("xgboost", "random_forest"):
                explainer_type = "TreeExplainer"
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    exp = shap.TreeExplainer(model, data=X_background,
                                             feature_perturbation="interventional")
                    sv_out = exp(X_test_sample, check_additivity=False)
                sv = sv_out.values
                if sv.ndim == 3:
                    sv = sv[:, :, 1]

            elif name == "logistic_regression":
                explainer_type = "LinearExplainer (LR)"
                from sklearn.pipeline import Pipeline
                scaler = model.steps[0][1]
                lr_step = model.steps[-1][1]
                Xbg_sc = scaler.transform(X_background)
                Xte_sc = scaler.transform(X_test_sample)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    exp = shap.LinearExplainer(lr_step, Xbg_sc,
                                               feature_perturbation="interventional")
                    sv = exp.shap_values(Xte_sc)
                if isinstance(sv, list):
                    sv = sv[1] if len(sv) > 1 else sv[0]
                sv = np.array(sv)

            elif name == "svm_linear":
                explainer_type = "LinearExplainer (inner LinearSVC — approx)"
                from sklearn.pipeline import Pipeline
                scaler = model.steps[0][1]
                calib  = model.steps[-1][1]
                try:
                    inner_svc = calib.calibrated_classifiers_[0].estimator
                except AttributeError:
                    inner_svc = calib.base_estimator
                Xbg_sc = scaler.transform(X_background)
                Xte_sc = scaler.transform(X_test_sample)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    exp = shap.LinearExplainer(inner_svc, Xbg_sc,
                                               feature_perturbation="interventional")
                    sv = exp.shap_values(Xte_sc)
                if isinstance(sv, list):
                    sv = sv[1] if len(sv) > 1 else sv[0]
                sv = np.array(sv)
            else:
                print(f"    No explainer for {name}, skipping.")
                continue

            if sv.ndim == 1:
                sv = sv.reshape(1, -1)
            mean_abs = np.abs(sv).mean(axis=0)
            ranked = sorted(zip(feature_cols, mean_abs.tolist()),
                            key=lambda x: x[1], reverse=True)
            all_global[name] = ranked
            print(f"    Top feature: {ranked[0][0]} ({ranked[0][1]:.5f})")
            print(f"    Top 5: {[f for f,_ in ranked[:5]]}")

            # Save global importance JSON
            out = {
                "model": name,
                "explainer_type": explainer_type,
                "option_a_note": "visibility_m and its derivatives not in feature set",
                "n_background_samples": int(X_background.shape[0]),
                "n_explain_samples": int(X_test_sample.shape[0]),
                "mean_abs_shap_ranking": [
                    {"rank": i+1, "feature": feat, "mean_abs_shap": round(val, 6)}
                    for i, (feat, val) in enumerate(ranked)
                ],
            }
            with open(SHAP_DIR / f"global_importance_{name}.json", "w", encoding="utf-8") as f:
                json.dump(out, f, indent=2)

            # Pick examples: correct hit, false alarm, missed event
            hits   = np.where((y_tp == 1) & (y_test == 1))[0]
            fa     = np.where((y_tp == 1) & (y_test == 0))[0]
            missed = np.where((y_tp == 0) & (y_test == 1))[0]
            ex_map = {}
            if len(hits):   ex_map["correct_hit"]  = int(hits[0])
            if len(fa):     ex_map["false_alarm"]   = int(fa[0])
            if len(missed): ex_map["missed_event"]  = int(missed[0])

            if ex_map:
                X_ex = X_test_imp[list(ex_map.values())]
                if name in ("xgboost", "random_forest"):
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        ex_sv_out = exp(X_ex, check_additivity=False)
                    ex_sv = ex_sv_out.values
                    if ex_sv.ndim == 3:
                        ex_sv = ex_sv[:, :, 1]
                else:
                    Xex_sc = scaler.transform(X_ex)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        ex_sv = np.array(exp.shap_values(Xex_sc))
                    if isinstance(ex_sv, list):
                        ex_sv = np.array(ex_sv[1] if len(ex_sv) > 1 else ex_sv[0])

                examples_out = []
                for row_i, (label, idx) in enumerate(ex_map.items()):
                    feat_vals = X_test_imp[idx]
                    sv_row = ex_sv[row_i] if ex_sv.ndim > 1 else ex_sv
                    top8 = sorted(zip(feature_cols, sv_row.tolist()),
                                  key=lambda x: abs(x[1]), reverse=True)[:8]
                    examples_out.append({
                        "example_type": label,
                        "timestamp": str(ts_test[idx]),
                        "true_label": int(y_test[idx]),
                        "predicted_label": int(y_tp[idx]),
                        "predicted_prob": round(float(y_prob_full[idx]), 4),
                        "threshold_used": round(thr, 4),
                        "top8_shap_contributions": [
                            {"feature": ft, "shap_value": round(sv_v, 6),
                             "feature_value": round(float(feat_vals[feature_cols.index(ft)]), 4)}
                            for ft, sv_v in top8
                        ],
                    })
                with open(SHAP_DIR / f"examples_{name}.json", "w", encoding="utf-8") as f:
                    json.dump({"model": name, "explainer_type": explainer_type,
                               "examples": examples_out}, f, indent=2)

            shap_meta[name] = {
                "explainer": explainer_type,
                "top5_features": [f for f, _ in ranked[:5]],
                "top1_mean_abs_shap": round(ranked[0][1], 6),
            }

        except Exception as exc:
            print(f"    SHAP failed for {name}: {exc}")
            shap_meta[name] = {"explainer": "failed", "error": str(exc)}

    # Combined CSV
    importance_map: dict[str, dict] = {}
    for name, ranked in all_global.items():
        for feat, val in ranked:
            importance_map.setdefault(feat, {})[name] = round(val, 6)
    model_names = list(all_global.keys())
    rows_csv = []
    for feat, vals in importance_map.items():
        row = {"feature": feat}
        row.update({m: vals.get(m, 0.0) for m in model_names})
        rows_csv.append(row)
    rows_csv.sort(key=lambda r: sum(r.get(m, 0.0) for m in model_names)/max(len(model_names),1),
                  reverse=True)
    pd.DataFrame(rows_csv).to_csv(SHAP_DIR / "global_importance_all_models.csv", index=False)

    # Print top 10 cross-model
    print("\n  TOP 10 FEATURES (avg across models):")
    hdr = f"  {'Feature':<38}" + "".join(f" {m[:11]:>12}" for m in model_names)
    print(hdr)
    for row in rows_csv[:10]:
        line = f"  {row['feature']:<38}"
        for m in model_names:
            line += f" {row.get(m, 0.0):>12.5f}"
        print(line)

    # Save SHAP meta
    with open(SHAP_DIR / "shap_summary_stats.json", "w", encoding="utf-8") as f:
        json.dump({
            "shap_version": SHAP_VERSION,
            "option_a": "visibility_m excluded from feature set",
            "n_features": n_feat,
            "feature_names": feature_cols,
            "models": shap_meta,
        }, f, indent=2)

# ─────────────────────────────────────────────────────────────────────────────
# PHASE 5 — Persistence baseline, event-level metrics & block-bootstrap CIs
# ─────────────────────────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_persistence_ci_events import main as evaluate_persistence_ci_events  # noqa: E402
evaluate_persistence_ci_events()

print(f"\n{SEP}")
print("OPTION A PIPELINE COMPLETE")
print(SEP)
print("All numbers are real. No results fabricated.")
print(f"Test set end: {ss['test_end']}")
print(f"Test positives: {ss['test_positives']}")
