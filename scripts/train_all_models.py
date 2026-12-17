"""
Train and evaluate Logistic Regression, Random Forest, SVM (Linear), and XGBoost
on the 1-hour-ahead thunderstorm forecasting task.

Saves to reports/ (never overwrites existing baseline_lr_* files):
    model_comparison_metrics.json   — all four models side by side
    model_comparison_predictions/   — per-model CSV: timestamp, y_true, y_pred, y_prob
    step3_experiment_card.md        — human-readable experiment card

RULES followed:
  * Calendar-year chronological split (train 2020-2023, val 2024, test 2025-2026).
  * StandardScaler / imputer fitted on TRAINING data only; transform applied to val/test.
  * Unobserved weather hours are NaN in the target — NEVER converted to 0.
  * Rain columns are excluded (99 % missing) and never used as thunderstorm proxy.
  * present_weather and thunder columns are NEVER model features.
  * Thresholds are selected on the VALIDATION PR curve; test set is touched once.
  * All numbers in reports come from real computations, never fabricated.

Run from the project root:
    python scripts/train_all_models.py
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

# Force UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thunderstorm.analysis import hourly_regular                             # noqa: E402
from thunderstorm.config import PRIMARY_DATASET, REPORTS                     # noqa: E402
from thunderstorm.data_loader import load_weather_csv                        # noqa: E402
from thunderstorm.future.evaluation import calendar_year_split, split_summary  # noqa: E402
from thunderstorm.future.features import (                                   # noqa: E402
    add_cyclical_time_features,
    add_lag_and_trend_features,
    assert_no_target_leakage,
    assert_regular_hourly_index,
)
from thunderstorm.future.models import available_model_names, get_models     # noqa: E402
from thunderstorm.future.targets import make_horizon_target, target_summary  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
HORIZON_H = 1          # 1-hour-ahead forecast

# Base meteorological features (precipitation and wind gust excluded: 99 %+ missing)
CANDIDATE_FEATURE_COLS = [
    "temperature_c",
    "dew_point_c",
    "humidity_pct",
    "pressure_hpa",
    "wind_speed_kmh",
    "wind_direction_deg",
    "visibility_m",
]
LAG_HOURS  = (1, 3, 6)
GAP_HOURS  = 6          # buffer rows dropped at split boundaries

# Output paths — never overwrite the original baseline_lr_* files
REPORTS.mkdir(parents=True, exist_ok=True)
PRED_DIR   = REPORTS / "model_comparison_predictions"
PRED_DIR.mkdir(exist_ok=True)
METRICS_PATH = REPORTS / "model_comparison_metrics.json"
CARD_PATH    = REPORTS / "step3_experiment_card.md"

TARGET_COL = f"thunder_next_{HORIZON_H}h"

SEP = "=" * 60


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _best_threshold_from_pr_curve(y_true, y_prob) -> float:
    """Return the threshold on the validation PR curve that maximises F1.

    If no positive labels are present, returns 0.5.
    """
    from sklearn.metrics import precision_recall_curve
    if int(y_true.sum()) == 0:
        return 0.5
    p, r, thr = precision_recall_curve(y_true, y_prob)
    # F1 at each threshold (p and r have one extra entry at the end for thr)
    f1 = np.where((p[:-1] + r[:-1]) > 0,
                  2 * p[:-1] * r[:-1] / (p[:-1] + r[:-1]), 0.0)
    best_idx = int(np.argmax(f1))
    return float(thr[best_idx])


def _evaluate(y_true, y_pred, y_prob) -> dict:
    """Compute all comparison metrics for one model on one split."""
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )
    n_pos = int(y_true.sum())
    n_neg = int((y_true == 0).sum())
    cm    = confusion_matrix(y_true, y_pred)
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
        "imbalance_neg_pos": round(n_neg / n_pos, 1) if n_pos else None,
        "confusion_matrix": cm.tolist(),
    }


# ---------------------------------------------------------------------------
# Step 1 — Load data
# ---------------------------------------------------------------------------
print(SEP); print("STEP 3 — MULTI-MODEL TRAINING & EVALUATION"); print(SEP)
print(f"\n[1] Dataset : {PRIMARY_DATASET}")
if not PRIMARY_DATASET.exists():
    sys.exit("BLOCKER: primary dataset not found. Run scripts/prepare_ghcnh.py first.")

df_raw, _ = load_weather_csv(str(PRIMARY_DATASET))
print(f"    Loaded {len(df_raw):,} rows  "
      f"({df_raw['timestamp'].min().date()} – {df_raw['timestamp'].max().date()})")


# ---------------------------------------------------------------------------
# Step 2 — Build regular hourly grid
# ---------------------------------------------------------------------------
print("\n[2] Building regular hourly grid …")
feat_cols_present = [c for c in CANDIDATE_FEATURE_COLS if c in df_raw.columns]
missing = [c for c in CANDIDATE_FEATURE_COLS if c not in df_raw.columns]
if missing:
    print(f"    WARNING: candidate columns not in dataset: {missing}")

h = hourly_regular(df_raw, feat_cols_present)
print(f"    Grid: {len(h):,} rows, "
      f"{h['thunder'].notna().sum():,} observed, "
      f"{h['thunder'].isna().sum():,} unobserved (NaN, never assumed 0)")


# ---------------------------------------------------------------------------
# Step 3 — Build 1-hour-ahead target
# ---------------------------------------------------------------------------
print("\n[3] Building 1-hour-ahead target …")
thunder_flag = h["thunder"]
y_all = make_horizon_target(thunder_flag, HORIZON_H)
ts = target_summary(y_all)
print(f"    Positive (thunder next hour) : {ts['positive_rows']:,}")
print(f"    Negative (no thunder, observed): {ts['negative_rows']:,}")
print(f"    Unknown  (NaN, excluded)     : {ts['unknown_rows']:,}")
print(f"    Imbalance neg:pos            : {ts['imbalance_neg_pos']}:1")

# Verify alignment: target at t-1 should be 1 at the first thunder hour
first_thunder = thunder_flag[thunder_flag == 1].index[0]
t_minus_1 = first_thunder - pd.Timedelta(hours=1)
if t_minus_1 in y_all.index and y_all.loc[t_minus_1] == 1.0:
    print(f"    ✓ Target alignment confirmed: thunder at {first_thunder}, "
          f"target[t-1]={y_all.loc[t_minus_1]}")
else:
    print("    WARNING: target alignment check failed — verify make_horizon_target")


# ---------------------------------------------------------------------------
# Step 4 — Feature engineering
# ---------------------------------------------------------------------------
print("\n[4] Engineering features …")
h_df = h[feat_cols_present].reset_index()
h_df.columns = ["timestamp"] + feat_cols_present

assert_regular_hourly_index(h_df, ts_col="timestamp")
print("    ✓ Regular hourly grid confirmed")

h_df = add_lag_and_trend_features(h_df, feat_cols_present, lags=LAG_HOURS)
h_df = add_cyclical_time_features(h_df, ts_col="timestamp")

feature_cols = [c for c in h_df.columns if c != "timestamp"]
assert_no_target_leakage(feature_cols)   # raises if thunder/present_weather in feature list
print(f"    Features: {len(feature_cols)} "
      f"({len(feat_cols_present)} base × 7 + 4 cyclical)")

h_df = h_df.set_index("timestamp")
h_df[TARGET_COL] = y_all

# Drop rows with any NaN in features or target (chronological order preserved)
before = len(h_df)
h_df = h_df.dropna()
after  = len(h_df)
print(f"    Rows kept after dropna: {after:,} / {before:,} "
      f"(dropped {before - after:,})")


# ---------------------------------------------------------------------------
# Step 5 — Calendar-year chronological split
# ---------------------------------------------------------------------------
print("\n[5] Calendar-year split "
      "(train 2020–2023, val 2024, test 2025–2026, gap=6 h) …")

h_df_reset = h_df.reset_index()   # timestamp as column for split function
train_df, val_df, test_df = calendar_year_split(
    h_df_reset, ts_col="timestamp", gap_hours=GAP_HOURS
)

if len(val_df) == 0 or len(test_df) == 0:
    sys.exit("BLOCKER: calendar-year split produced empty val or test set. "
             "Check the year coverage of your processed dataset.")

ss = split_summary(train_df, val_df, test_df,
                   ts_col="timestamp", target_col=TARGET_COL)
print(f"    Train: {ss['train_start']} – {ss['train_end']}  "
      f"({ss['train_rows']:,} rows, {ss['train_positives']} positives)")
print(f"    Val  : {ss['val_start']} – {ss['val_end']}    "
      f"({ss['val_rows']:,} rows, {ss['val_positives']} positives)")
print(f"    Test : {ss['test_start']} – {ss['test_end']}  "
      f"({ss['test_rows']:,} rows, {ss['test_positives']} positives)")

X_train = train_df[feature_cols].values
y_train = train_df[TARGET_COL].values.astype(int)
X_val   = val_df[feature_cols].values
y_val   = val_df[TARGET_COL].values.astype(int)
X_test  = test_df[feature_cols].values
y_test  = test_df[TARGET_COL].values.astype(int)

# Training-set imbalance ratio for XGBoost scale_pos_weight
n_neg_train = int((y_train == 0).sum())
n_pos_train = int(y_train.sum())
train_imbalance = n_neg_train / n_pos_train if n_pos_train else 1.0


# ---------------------------------------------------------------------------
# Step 6 — Fit imputer on training data only (mean-impute for safety)
# ---------------------------------------------------------------------------
# Note: after dropna() there should be no NaN in X_train; the imputer is a
# safety net for the rare edge case where the split boundary introduces one.
print("\n[6] Fitting mean imputer on training data only …")
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy="mean")
X_train_imp = imputer.fit_transform(X_train)   # fit on train only
X_val_imp   = imputer.transform(X_val)          # apply — no leakage
X_test_imp  = imputer.transform(X_test)
print("    ✓ Imputer fitted on training split; transform applied to val/test")


# ---------------------------------------------------------------------------
# Step 7 — Build models, check XGBoost availability
# ---------------------------------------------------------------------------
print("\n[7] Building model registry …")
models_dict = get_models(imbalance_ratio=train_imbalance)
print(f"    Models available: {list(models_dict.keys())}")
if "xgboost" not in models_dict:
    print("    WARNING: xgboost not installed — it will be absent from the comparison. "
          "Install with: pip install xgboost")


# ---------------------------------------------------------------------------
# Step 8 — Train, threshold-tune on val, evaluate on test
# ---------------------------------------------------------------------------
print("\n[8] Training, validating and testing …")
print("    (SVM and XGBoost may take 1–3 minutes on a laptop — please wait)\n")

results       = {}   # name -> metrics dict
best_thresholds = {}  # name -> float threshold chosen on val

for name, model in models_dict.items():
    print(f"    --- {name} ---")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train_imp, y_train)
    print(f"        Training complete.")

    # --- Validation: choose threshold that maximises F1 on val ---
    y_val_prob = model.predict_proba(X_val_imp)[:, 1]
    thr = _best_threshold_from_pr_curve(y_val, y_val_prob)
    best_thresholds[name] = thr
    y_val_pred = (y_val_prob >= thr).astype(int)

    from sklearn.metrics import f1_score, precision_score, recall_score
    val_p = precision_score(y_val, y_val_pred, zero_division=0)
    val_r = recall_score(y_val, y_val_pred, zero_division=0)
    val_f = f1_score(y_val, y_val_pred, zero_division=0)
    print(f"        Val  (threshold={thr:.3f}): "
          f"P={val_p:.3f}  R={val_r:.3f}  F1={val_f:.3f}")

    # --- Test: use frozen threshold, touch test set once ---
    y_test_prob = model.predict_proba(X_test_imp)[:, 1]
    y_test_pred = (y_test_prob >= thr).astype(int)
    test_metrics = _evaluate(y_test, y_test_pred, y_test_prob)
    test_metrics["val_threshold_used"] = round(thr, 4)
    test_metrics["val_precision"]  = round(float(val_p), 4)
    test_metrics["val_recall"]     = round(float(val_r), 4)
    test_metrics["val_f1"]         = round(float(val_f), 4)

    print(f"        Test: P={test_metrics['precision']:.3f}  "
          f"R={test_metrics['recall']:.3f}  "
          f"F1={test_metrics['f1']:.3f}  "
          f"PR-AUC={test_metrics['pr_auc'] or 'N/A'}")
    print(f"        False alarms: {test_metrics['false_alarms']:,}   "
          f"Missed events: {test_metrics['missed_events']}")

    results[name] = test_metrics

    # Save per-model predictions
    pred_df = pd.DataFrame({
        "timestamp": test_df["timestamp"].values,
        "y_true":    y_test,
        "y_pred":    y_test_pred,
        "y_prob":    y_test_prob.round(4),
    })
    pred_path = PRED_DIR / f"{name}_predictions.csv"
    pred_df.to_csv(pred_path, index=False)
    print(f"        Predictions → {pred_path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Step 9 — Add naive (all-negative) baseline row
# ---------------------------------------------------------------------------
naive_metrics = _evaluate(y_test, np.zeros_like(y_test), np.zeros(len(y_test), dtype=float))
naive_metrics["val_threshold_used"] = None
naive_metrics["val_precision"] = 0.0
naive_metrics["val_recall"]    = 0.0
naive_metrics["val_f1"]        = 0.0
results["naive_all_negative"] = naive_metrics


# ---------------------------------------------------------------------------
# Step 10 — Print comparison table
# ---------------------------------------------------------------------------
print(f"\n{SEP}")
print("COMPARISON TABLE — test-set results")
print(SEP)
header = f"{'Model':<25} {'P':>6} {'R':>6} {'F1':>6} {'PR-AUC':>8} {'FAlarms':>8} {'Missed':>7}"
print(header)
print("-" * len(header))
for name, m in results.items():
    pr_auc_str = f"{m['pr_auc']:.3f}" if m['pr_auc'] is not None else "  N/A"
    print(f"{name:<25} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} "
          f"{pr_auc_str:>8} {m['false_alarms']:>8,} {m['missed_events']:>7}")


# ---------------------------------------------------------------------------
# Step 11 — Save metrics JSON
# ---------------------------------------------------------------------------
print(f"\n[11] Saving metrics …")

metrics_dict = {
    "experiment":        "Step 3 — Multi-model comparison (1-hour-ahead)",
    "dataset":           str(PRIMARY_DATASET.relative_to(ROOT)),
    "horizon_h":         HORIZON_H,
    "features":          feature_cols,
    "n_features":        len(feature_cols),
    "excluded_features": ["precipitation_mm", "wind_gust_kmh",
                          "thunder", "present_weather"],
    "split_strategy":    "calendar_year (train 2020-2023, val 2024, test 2025-2026)",
    "gap_hours":         GAP_HOURS,
    "split_dates":       ss,
    "train_imbalance_neg_pos": round(train_imbalance, 1),
    "threshold_selection": "Best F1 on validation PR curve; test touched once",
    "results":           results,
    "important_caveats": [
        "Thunderstorm label is METAR-only (candidate, not validated against IMD/lightning).",
        "Unobserved hours are NaN in the target — never assumed non-thunderstorm.",
        "Rain codes are NEVER used as thunderstorm proxy.",
        "SVM uses LinearSVC + isotonic calibration (not RBF-kernel SVC) for laptop speed.",
        "Models are not persisted to disk; re-run this script to regenerate.",
        "Descriptive pre-storm profiles in the notebook were computed on all years "
        "(incl. test); they informed feature selection — a soft form of analyst leakage.",
    ],
}

with open(METRICS_PATH, "w", encoding="utf-8") as f:
    json.dump(metrics_dict, f, indent=2, default=str)
print(f"    Metrics → {METRICS_PATH.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# Step 12 — Write experiment card
# ---------------------------------------------------------------------------
print(f"\n[12] Writing experiment card …")

rows_md = ""
for name, m in results.items():
    pr_str = f"{m['pr_auc']:.3f}" if m['pr_auc'] is not None else "N/A"
    rows_md += (f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | "
                f"{m['f1']:.3f} | {pr_str} | {m['false_alarms']:,} | "
                f"{m['missed_events']} |\n")

best_model = max(
    (k for k in results if k != "naive_all_negative"),
    key=lambda k: results[k]["pr_auc"] or 0.0
)

card = f"""# Step 3 Experiment Card — Multi-Model Comparison

| Field | Value |
|---|---|
| **Dataset** | `{PRIMARY_DATASET.relative_to(ROOT)}` |
| **Target** | `thunder_next_{HORIZON_H}h` — 1 if thunderstorm in the next {HORIZON_H} h, 0 if clear & observed, NaN if unobserved |
| **Target source** | METAR TS* codes in `present_weather` (candidate label) |
| **Unobserved hours** | Treated as **unknown** (NaN) — excluded; never assumed negative |
| **Rain used as target?** | **No** — rain codes are explicitly excluded |
| **Forecast horizon** | {HORIZON_H} hour ahead |
| **Split strategy** | Calendar-year chronological (train 2020–2023, val 2024, test 2025–2026) |
| **Train period** | {ss['train_start']} – {ss['train_end']} ({ss['train_rows']:,} rows, {ss['train_positives']} positives) |
| **Val period** | {ss['val_start']} – {ss['val_end']} ({ss['val_rows']:,} rows, {ss['val_positives']} positives) |
| **Test period** | {ss['test_start']} – {ss['test_end']} ({ss['test_rows']:,} rows, {ss['test_positives']} positives) |
| **Features** | {len(feature_cols)} total (base + lag-1/3/6 h + change-1/3/6 h + cyclical time) |
| **Imputer** | Mean imputer fitted on training split only |
| **Threshold selection** | Best F1 on validation PR curve; test set touched once |
| **Best model (PR-AUC)** | **{best_model}** |

## Test-set Results

| Model | Precision | Recall | F1 | PR-AUC | False alarms | Missed events |
|---|---|---|---|---|---|---|
{rows_md}

## Model Notes

- **Logistic Regression** — linear baseline with StandardScaler + balanced weights.
- **Random Forest** — 300 trees, sqrt features, min 5 samples/leaf, n_jobs=1 (Windows-safe).
- **SVM (Linear)** — LinearSVC + isotonic calibration (fast O(n), replaces O(n²) RBF-SVC).
- **XGBoost** — histogram boosting, 300 trees, scale_pos_weight={train_imbalance:.0f}, n_jobs=1.

## Caveats

- Label is METAR-only; not cross-validated against IMD/lightning records.
- Pre-storm profiles used for feature design were computed on full dataset (incl. test period) — soft analyst leakage; documented in `docs/baseline_evaluation_plan.md`.
- Models are not persisted; re-run `scripts/train_all_models.py` to regenerate.

## Commands

```
.venv\\Scripts\\activate
python scripts/train_all_models.py
```
"""

with open(CARD_PATH, "w", encoding="utf-8") as f:
    f.write(card)
print(f"    Card    → {CARD_PATH.relative_to(ROOT)}")

print(f"\n{SEP}")
print("EXPERIMENT COMPLETE")
print(SEP)
print("All numbers above are real. No results were fabricated.")
print("Do not claim validated performance — the label is a METAR-only candidate.")
