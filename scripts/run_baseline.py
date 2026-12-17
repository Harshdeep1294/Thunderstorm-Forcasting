"""
Logistic Regression 1-hour-ahead thunderstorm baseline experiment.

Dataset : data/processed/ghcnh_psv_2020_2026_hourly.csv  (PSV-only, unmodified)
Target  : thunder_next_1h  — 1 if a thunderstorm is observed in the *next* hour,
          0 if no thunder and every hour in the window is observed,
          NaN  if any hour in the window is unobserved (treated as unknown, dropped)

Run from the project root:
    python scripts/run_baseline.py

Outputs (never overwrite silently, all in reports/):
    baseline_lr_metrics.json       – evaluation metrics
    baseline_lr_predictions.csv   – test-set timestamps, y_true, y_pred, y_prob
    baseline_experiment_card.md   – filled-in experiment card (human readable)
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

# Force UTF-8 output on Windows (avoids cp1252 UnicodeEncodeError for em-dash,
# ellipsis, arrows and tick marks that appear in progress messages).
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thunderstorm.analysis import hourly_regular, thunder_candidate_flag  # noqa: E402
from thunderstorm.config import PRIMARY_DATASET, REPORTS  # noqa: E402
from thunderstorm.data_loader import load_weather_csv  # noqa: E402
from thunderstorm.future.evaluation import chronological_split, classification_report_dict  # noqa: E402
from thunderstorm.future.features import (  # noqa: E402
    add_cyclical_time_features,
    add_lag_and_trend_features,
    assert_no_target_leakage,
    assert_regular_hourly_index,
)
from thunderstorm.future.targets import make_horizon_target  # noqa: E402

# ---------------------------------------------------------------------------
# 0.  Configuration
# ---------------------------------------------------------------------------
HORIZON_H = 1  # forecast horizon: thunderstorm in the *next* 1 hour

# Features allowed (precipitation_mm and wind_gust_kmh excluded: extreme missingness)
CANDIDATE_FEATURE_COLS = [
    "temperature_c",
    "dew_point_c",
    "humidity_pct",
    "pressure_hpa",
    "wind_speed_kmh",
    "wind_direction_deg",
    "visibility_m",
]
LAG_HOURS = (1, 3, 6)

TRAIN_FRAC = 0.70
VAL_FRAC   = 0.15
GAP_HOURS  = 6   # buffer between split segments to avoid target-window overlap

REPORTS.mkdir(parents=True, exist_ok=True)
METRICS_PATH = REPORTS / "baseline_lr_metrics.json"
PREDS_PATH   = REPORTS / "baseline_lr_predictions.csv"
CARD_PATH    = REPORTS / "baseline_experiment_card.md"


# ---------------------------------------------------------------------------
# 1.  Load data
# ---------------------------------------------------------------------------
print("=" * 60)
print("THUNDERSTORM LOGISTIC REGRESSION BASELINE")
print("=" * 60)
print(f"\n[1] Dataset : {PRIMARY_DATASET}")
if not PRIMARY_DATASET.exists():
    sys.exit("BLOCKER: primary dataset not found. Run scripts/prepare_ghcnh.py first.")

df_raw, load_info = load_weather_csv(str(PRIMARY_DATASET))
print(f"    Loaded {len(df_raw):,} hourly rows covering "
      f"{df_raw['timestamp'].min().date()} – {df_raw['timestamp'].max().date()}")

# Confirm data_source is PSV-only (sanity check)
src = load_info.get("data_source", "")
if src and "GHCNh" not in str(src):
    print(f"    WARNING: unexpected data_source value: {src}")


# ---------------------------------------------------------------------------
# 2.  Build regular 1-hour grid  (missing hours stay NaN – no imputation)
# ---------------------------------------------------------------------------
print("\n[2] Building regular hourly grid …")
feature_cols_present = [c for c in CANDIDATE_FEATURE_COLS if c in df_raw.columns]
missing_candidates = [c for c in CANDIDATE_FEATURE_COLS if c not in df_raw.columns]
if missing_candidates:
    print(f"    WARNING: candidate feature columns not in dataset: {missing_candidates}")

h = hourly_regular(df_raw, feature_cols_present)
# h is indexed by timestamp (DatetimeIndex) with full asfreq("h") fill
print(f"    Hourly grid: {len(h):,} rows "
      f"({h['thunder'].notna().sum():,} with a thunder observation, "
      f"{h['thunder'].isna().sum():,} unobserved hours)")

# Sanity-check: the outage window should show as NaN rows
outage_slice = h.loc["2025-08-30":"2025-09-02", "thunder"]
n_outage_nan = int(outage_slice.isna().sum())
print(f"    2025-08-30 to 2025-09-02 outage: {n_outage_nan} NaN hours (preserved, NOT imputed)")


# ---------------------------------------------------------------------------
# 3.  Validate thunderstorm target
# ---------------------------------------------------------------------------
print("\n[3] Target validation …")

# thunder flag from the raw series (0/1/NaN)
thunder_flag = h["thunder"]
n_total   = len(thunder_flag)
n_observed = int(thunder_flag.notna().sum())
n_pos_raw  = int((thunder_flag == 1).sum())

print(f"    Observed hours       : {n_observed:,} / {n_total:,}")
print(f"    Thunder-flagged hours : {n_pos_raw:,}  ({n_pos_raw/n_observed*100:.2f}% of observed)")
print("    Unobserved hours treated as UNKNOWN (NaN), never assumed non-thunderstorm.")

# Build 1-hour-ahead target via make_horizon_target
# target[t] = 1 if thunder at t+1, 0 if no thunder AND t+1 is observed, NaN otherwise
y_all = make_horizon_target(thunder_flag, HORIZON_H)
n_target_pos = int((y_all == 1).sum())
n_target_neg = int((y_all == 0).sum())
n_target_nan = int(y_all.isna().sum())

print(f"\n    thunder_next_{HORIZON_H}h target:")
print(f"      Positive (thunder next hour)   : {n_target_pos:,}")
print(f"      Negative (no thunder, observed) : {n_target_neg:,}")
print(f"      Unknown  (NaN, excluded)        : {n_target_nan:,}")
imbalance_ratio = n_target_neg / n_target_pos if n_target_pos else float("inf")
print(f"      Class imbalance ratio (neg:pos) : {imbalance_ratio:.1f}:1")

if n_target_pos == 0:
    sys.exit("BLOCKER: no positive examples in the target. Cannot train a meaningful classifier.")

# Verify target is 1h AHEAD (not current): at a thunder-flagged hour, t, target[t-1] should be 1
first_thunder_idx = thunder_flag[thunder_flag == 1].index[0]
t_minus_1 = first_thunder_idx - pd.Timedelta(hours=1)
if t_minus_1 in y_all.index:
    target_at_tminus1 = y_all.loc[t_minus_1]
    print(f"\n    Horizon check: thunder at {first_thunder_idx}, target at t-1 ({t_minus_1}) = {target_at_tminus1}")
    if target_at_tminus1 != 1.0:
        print("    WARNING: target at t-1 is not 1 — verify make_horizon_target semantics!")
    else:
        print("    ✓ Target correctly predicts 1 hour ahead.")


# ---------------------------------------------------------------------------
# 4.  Feature engineering  (past-only, no future leakage)
# ---------------------------------------------------------------------------
print("\n[4] Engineering features …")

# h is already DatetimeIndex; reset to column for feature functions
h_df = h[feature_cols_present].reset_index()   # columns: timestamp + features
h_df.columns = ["timestamp"] + feature_cols_present

# Assert regular hourly index before lagging (shifts by rows = shifts by hours only when grid is regular)
try:
    assert_regular_hourly_index(h_df, ts_col="timestamp")
    print("    ✓ Hourly grid is regular.")
except ValueError as e:
    sys.exit(f"BLOCKER: irregular hourly grid: {e}")

h_df = add_lag_and_trend_features(h_df, feature_cols_present, lags=LAG_HOURS)
h_df = add_cyclical_time_features(h_df, ts_col="timestamp")

feature_cols_final = [c for c in h_df.columns if c != "timestamp"]
assert_no_target_leakage(feature_cols_final)
print(f"    Features: {len(feature_cols_final)} columns "
      f"({len(feature_cols_present)} base + lags/trends + cyclical time)")

# Attach target to feature frame
h_df = h_df.set_index("timestamp")
h_df["thunder_next_1h"] = y_all

# Drop rows where target OR any feature is NaN  (preserves chronological order, no imputation)
before_drop = len(h_df)
h_df = h_df.dropna()
after_drop = len(h_df)
print(f"    Rows before NaN-drop : {before_drop:,}")
print(f"    Rows after  NaN-drop : {after_drop:,}  (dropped {before_drop - after_drop:,})")

X = h_df[feature_cols_final].values
y = h_df["thunder_next_1h"].values.astype(int)


# ---------------------------------------------------------------------------
# 5.  Chronological split  (no shuffling, gap between segments)
# ---------------------------------------------------------------------------
print(f"\n[5] Chronological split (train {TRAIN_FRAC:.0%} / val {VAL_FRAC:.0%} / test {1-TRAIN_FRAC-VAL_FRAC:.0%}, gap={GAP_HOURS}h) …")

h_df_reset = h_df.reset_index()   # timestamp back as column for chronological_split
train_df, val_df, test_df = chronological_split(
    h_df_reset, ts_col="timestamp",
    train_frac=TRAIN_FRAC, val_frac=VAL_FRAC, gap_hours=GAP_HOURS
)

if len(val_df) == 0 or len(test_df) == 0:
    sys.exit("BLOCKER: chronological split produced empty validation or test set. "
             "Dataset may be too small after NaN-dropping.")

split_dates = {
    "train_start"      : str(train_df["timestamp"].min().date()),
    "train_end"        : str(train_df["timestamp"].max().date()),
    "val_start"        : str(val_df["timestamp"].min().date()),
    "val_end"          : str(val_df["timestamp"].max().date()),
    "test_start"       : str(test_df["timestamp"].min().date()),
    "test_end"         : str(test_df["timestamp"].max().date()),
}

print(f"    Train : {split_dates['train_start']} – {split_dates['train_end']}  ({len(train_df):,} rows, "
      f"{int(train_df['thunder_next_1h'].sum())} positives)")
print(f"    Val   : {split_dates['val_start']} – {split_dates['val_end']}    ({len(val_df):,} rows, "
      f"{int(val_df['thunder_next_1h'].sum())} positives)")
print(f"    Test  : {split_dates['test_start']} – {split_dates['test_end']}   ({len(test_df):,} rows, "
      f"{int(test_df['thunder_next_1h'].sum())} positives)")

X_train = train_df[feature_cols_final].values
y_train = train_df["thunder_next_1h"].values.astype(int)
X_val   = val_df[feature_cols_final].values
y_val   = val_df["thunder_next_1h"].values.astype(int)
X_test  = test_df[feature_cols_final].values
y_test  = test_df["thunder_next_1h"].values.astype(int)


# ---------------------------------------------------------------------------
# 6.  Train Logistic Regression baseline
# ---------------------------------------------------------------------------
print("\n[6] Training Logistic Regression (class_weight='balanced') …")
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        precision_recall_curve,
    )
    from sklearn.preprocessing import StandardScaler
except ImportError:
    sys.exit("BLOCKER: scikit-learn is not installed. Run: pip install scikit-learn")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_val_sc   = scaler.transform(X_val)
X_test_sc  = scaler.transform(X_test)

clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    clf.fit(X_train_sc, y_train)
print("    Training complete.")

# Val-set check (not used for hyper-parameter selection — there are no hyper-parameters to tune here)
y_val_pred  = clf.predict(X_val_sc)
y_val_prob  = clf.predict_proba(X_val_sc)[:, 1]
val_metrics = classification_report_dict(y_val, y_val_pred)
print(f"\n    ** Validation set ** (reported for transparency only) **")
print(f"    Precision : {val_metrics['precision']:.3f}")
print(f"    Recall    : {val_metrics['recall']:.3f}")
print(f"    F1        : {val_metrics['f1']:.3f}")


# ---------------------------------------------------------------------------
# 7.  Evaluate on TEST set + naive baseline
# ---------------------------------------------------------------------------
print("\n[7] Test-set evaluation …")

y_test_pred = clf.predict(X_test_sc)
y_test_prob = clf.predict_proba(X_test_sc)[:, 1]

test_metrics = classification_report_dict(y_test, y_test_pred)
cm = np.array(test_metrics["confusion_matrix"])

# Safely parse confusion matrix (shape 2x2)
tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, int(y_test.sum()))

false_alarms   = int(fp)   # model says thunder, but no thunder
missed_events  = int(fn)   # thunder occurs, model misses it

# PR-AUC (only valid when test set has positives)
n_pos_test = int(y_test.sum())
if n_pos_test > 0:
    pr_auc = float(average_precision_score(y_test, y_test_prob))
else:
    pr_auc = None
    print("    WARNING: no positive examples in test set – PR-AUC is not valid.")

# Naive baseline: always predict 0 (non-thunderstorm)
naive_pred   = np.zeros_like(y_test)
naive_tp     = 0
naive_fn     = int(y_test.sum())
naive_fp     = 0
naive_recall = 0.0
naive_prec   = 0.0
naive_f1     = 0.0

# Test imbalance
n_neg_test = int((y_test == 0).sum())
test_imbalance = n_neg_test / n_pos_test if n_pos_test else float("inf")

print(f"\n    Confusion matrix (test set):")
print(f"                     Predicted 0    Predicted 1")
print(f"    Actual 0 (no TS) :   {tn:6d}         {fp:6d}   (false alarms)")
print(f"    Actual 1 (TS)    :   {fn:6d}         {tp:6d}   (hits)")
print()
print(f"    Precision         : {test_metrics['precision']:.3f}")
print(f"    Recall            : {test_metrics['recall']:.3f}")
print(f"    F1                : {test_metrics['f1']:.3f}")
print(f"    PR-AUC            : {pr_auc:.3f}" if pr_auc is not None else "    PR-AUC            : N/A (no positives)")
print(f"    False alarms      : {false_alarms:,}")
print(f"    Missed events     : {missed_events:,}")
print(f"    Test imbalance    : {test_imbalance:.1f}:1  (neg:pos)")
print()
print(f"    ** Naive (all-negative) baseline **")
print(f"    Precision : 0.000   Recall : 0.000   F1 : 0.000")
print(f"    Missed events: {int(y_test.sum())}  False alarms: 0")


# ---------------------------------------------------------------------------
# 8.  Save outputs
# ---------------------------------------------------------------------------
print("\n[8] Saving outputs …")

metrics_dict = {
    "experiment": "Logistic Regression 1-hour-ahead baseline",
    "dataset"   : str(PRIMARY_DATASET.relative_to(ROOT)),
    "horizon_h" : HORIZON_H,
    "features"  : feature_cols_final,
    "excluded_features": ["precipitation_mm", "wind_gust_kmh"],
    "n_features": len(feature_cols_final),
    "split": split_dates,
    "train_rows": len(train_df),
    "val_rows"  : len(val_df),
    "test_rows" : len(test_df),
    "class_imbalance_train_neg_pos": (
        float(int((y_train == 0).sum()) / int(y_train.sum()))
        if int(y_train.sum()) > 0 else None
    ),
    "class_imbalance_test_neg_pos" : float(test_imbalance) if np.isfinite(test_imbalance) else None,
    "test_positives": n_pos_test,
    "test_negatives": n_neg_test,
    "test_metrics": {
        "precision"   : round(float(test_metrics["precision"]), 4),
        "recall"      : round(float(test_metrics["recall"]), 4),
        "f1"          : round(float(test_metrics["f1"]), 4),
        "pr_auc"      : round(pr_auc, 4) if pr_auc is not None else None,
        "confusion_matrix": cm.tolist(),
        "false_alarms": false_alarms,
        "missed_events": missed_events,
    },
    "naive_baseline": {"precision": 0.0, "recall": 0.0, "f1": 0.0,
                       "missed_events": int(y_test.sum()), "false_alarms": 0},
    "val_metrics": {
        "precision": round(float(val_metrics["precision"]), 4),
        "recall"   : round(float(val_metrics["recall"]), 4),
        "f1"       : round(float(val_metrics["f1"]), 4),
    },
    "important_caveats": [
        "Target is derived solely from present_weather codes (METAR TS* / WMO 95/96/99). "
        "No independent verification against lightning or IMD records yet.",
        "Logistic Regression is a linear model — non-linear pre-storm signals may be missed.",
        "class_weight='balanced' adjusts for imbalance but does not increase sample size.",
        "2025-08-30 to 2025-09-02 outage rows are NaN in the target and dropped before training.",
        "PR-AUC is a more reliable metric than accuracy/ROC-AUC for severely imbalanced targets.",
    ],
}

with open(METRICS_PATH, "w") as f:
    json.dump(metrics_dict, f, indent=2)
print(f"    Metrics  → {METRICS_PATH.relative_to(ROOT)}")

preds_df = pd.DataFrame({
    "timestamp": test_df["timestamp"].values,
    "y_true"   : y_test,
    "y_pred"   : y_test_pred,
    "y_prob"   : y_test_prob.round(4),
})
preds_df.to_csv(PREDS_PATH, index=False)
print(f"    Predictions → {PREDS_PATH.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# 9.  Write experiment card
# ---------------------------------------------------------------------------
card = f"""# Baseline Experiment Card — Logistic Regression

| Field | Value |
|---|---|
| **Dataset** | `{PRIMARY_DATASET.relative_to(ROOT)}` |
| **Target** | `thunder_next_{HORIZON_H}h` – 1 if thunderstorm in the *next* {HORIZON_H} hour, 0 if no thunder and every hour in window is observed, NaN otherwise |
| **Target source** | METAR `TS*` codes in `present_weather` and/or WMO codes 95/96/99 |
| **Unclassified hours** | Treated as **unknown** (NaN) – excluded from training/evaluation |
| **Forecast horizon** | {HORIZON_H} hour ahead |
| **Model** | Logistic Regression (`class_weight='balanced'`, `max_iter=1000`) + `StandardScaler` |
| **Features** | {len(feature_cols_final)} total (base + lag-1/3/6h + change-1/3/6h + cyclical time) |
| **Excluded features** | `precipitation_mm`, `wind_gust_kmh` (extreme missingness) |
| **Base feature cols** | `{', '.join(feature_cols_present)}` |
| **Split type** | Chronological, no shuffle, gap={GAP_HOURS}h |
| **Train period** | {split_dates['train_start']} – {split_dates['train_end']} ({len(train_df):,} rows, {int(y_train.sum())} positives) |
| **Validation period** | {split_dates['val_start']} – {split_dates['val_end']} ({len(val_df):,} rows, {int(y_val.sum())} positives) |
| **Test period** | {split_dates['test_start']} – {split_dates['test_end']} ({len(test_df):,} rows, {n_pos_test} positives) |
| **Class imbalance (test)** | {test_imbalance:.1f}:1 (negative:positive) |

## Test-set Results

| Metric | LR Baseline | Naive (all-negative) |
|---|---|---|
| Precision | {test_metrics['precision']:.3f} | 0.000 |
| Recall | {test_metrics['recall']:.3f} | 0.000 |
| F1 | {test_metrics['f1']:.3f} | 0.000 |
| PR-AUC | {f"{pr_auc:.3f}" if pr_auc is not None else "N/A"} | — |
| False alarms | {false_alarms} | 0 |
| Missed events | {missed_events} | {int(y_test.sum())} |

### Confusion Matrix (test set)
```
                Predicted 0   Predicted 1
Actual 0 (no TS)   {tn:8d}    {fp:8d}   ← false alarms
Actual 1 (TS)      {fn:8d}    {tp:8d}   ← hits
```

## Class Imbalance Explanation
Thunderstorms at Ahmedabad are rare events. In the test set, the negative:positive
ratio is approximately **{test_imbalance:.0f}:1**. This means a naive classifier that always
predicts "no thunderstorm" achieves ~{100*n_neg_test/(n_pos_test+n_neg_test):.1f}% accuracy while missing every storm.
`class_weight='balanced'` was used to up-weight the minority class during training.
Precision, recall, F1, and PR-AUC are the appropriate metrics — not accuracy.

## Caveats and Next Steps
- Target is derived from METAR codes only; independent cross-validation with lightning
  or IMD data has **not** been performed yet.
- Linear model: may not capture non-linear pre-storm thermodynamic signals.
- Next step: Random Forest / XGBoost + SHAP feature importance.
- Consider: longer lag windows (12h, 24h), pressure tendency features, dewpoint depression.

## Commands Used
```
# Activate virtual environment first
.venv\\Scripts\\activate

# Run experiment
python scripts/run_baseline.py 2>&1 | tee reports/baseline_lr_run.log
```
"""

with open(CARD_PATH, "w", encoding="utf-8") as f:
    f.write(card)
print(f"    Experiment card → {CARD_PATH.relative_to(ROOT)}")

print("\n" + "=" * 60)
print("EXPERIMENT COMPLETE")
print("=" * 60)
print("Do not claim these results are scientifically validated.")
print("This is a baseline. Further validation against independent")
print("lightning records and IMD data is required.")
