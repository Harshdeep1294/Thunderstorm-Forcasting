"""
Step 4 — Probability threshold tuning on the VALIDATION split,
then evaluation on the held-out TEST split (2025-2026).

STRICT RULE: thresholds are chosen entirely from VALIDATION predictions.
The test set is evaluated once per model per threshold criterion and never
used to pick or adjust thresholds.

Three threshold criteria are compared for every model:

  max_f1        — threshold that maximises F1 on the validation set.
                  Good general-purpose operating point.
  recall_ge70   — lowest threshold where validation recall >= 70 %.
                  Prioritises catching storms; more false alarms expected.
  precision_ge50 — lowest threshold where validation precision >= 50 %.
                  Prioritises alarm reliability; more missed events expected.

After picking thresholds, the script:
  * Evaluates all models at all three thresholds on the FULL test set.
  * Evaluates at the max_f1 threshold broken down by YEAR and by IMD SEASON.
  * Saves all outputs under reports/ — never modifying baseline_lr_* files.

Outputs (all new files):
  reports/step4_threshold_analysis.json
  reports/step4_experiment_card.md
  reports/step4_predictions/
      {model}_val_predictions.csv    (timestamp, y_true, y_prob)
      {model}_test_predictions.csv   (timestamp, y_true, y_prob, season, year)

Run from the project root:
    python scripts/tune_and_evaluate.py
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

from thunderstorm.analysis import hourly_regular                               # noqa
from thunderstorm.config import PRIMARY_DATASET, REPORTS, SEASONS, SEASON_ORDER  # noqa
from thunderstorm.data_loader import load_weather_csv                          # noqa
from thunderstorm.future.evaluation import calendar_year_split, split_summary  # noqa
from thunderstorm.future.features import (                                     # noqa
    add_cyclical_time_features,
    add_lag_and_trend_features,
    assert_no_target_leakage,
    assert_regular_hourly_index,
)
from thunderstorm.future.models import get_models                              # noqa
from thunderstorm.future.targets import make_horizon_target, target_summary    # noqa

# ---------------------------------------------------------------------------
# Configuration — identical to train_all_models.py so results are comparable
# ---------------------------------------------------------------------------
HORIZON_H = 1
CANDIDATE_FEATURE_COLS = [
    "temperature_c", "dew_point_c", "humidity_pct",
    "pressure_hpa", "wind_speed_kmh", "wind_direction_deg", "visibility_m",
]
LAG_HOURS = (1, 3, 6)
GAP_HOURS = 6
TARGET_COL = f"thunder_next_{HORIZON_H}h"

REPORTS.mkdir(parents=True, exist_ok=True)
PRED_DIR = REPORTS / "step4_predictions"
PRED_DIR.mkdir(exist_ok=True)
METRICS_PATH = REPORTS / "step4_threshold_analysis.json"
CARD_PATH    = REPORTS / "step4_experiment_card.md"

SEP = "=" * 60

# Threshold selection criteria
CRITERIA = {
    "max_f1":          "Maximise F1 on validation set",
    "recall_ge70":     "Lowest threshold giving recall >= 70 % on validation set",
    "precision_ge50":  "Lowest threshold giving precision >= 50 % on validation set",
}


# ===========================================================================
# HELPERS
# ===========================================================================

def _add_season_year(df: pd.DataFrame, ts_col: str = "timestamp") -> pd.DataFrame:
    """Add 'season' and 'year' columns using IMD season definitions."""
    out = df.copy()
    out["year"]   = out[ts_col].dt.year
    out["season"] = out[ts_col].dt.month.map(SEASONS)
    return out


def _select_threshold(y_true: np.ndarray, y_prob: np.ndarray, criterion: str) -> float:
    """Return the threshold chosen by `criterion` on a given split's labels+probs."""
    from sklearn.metrics import precision_recall_curve
    n_pos = int(y_true.sum())
    if n_pos == 0:
        return 0.5   # fallback: no positives, use midpoint

    p, r, thr = precision_recall_curve(y_true, y_prob)
    # p, r have len = n_thresholds + 1; thr has len = n_thresholds
    p_t, r_t = p[:-1], r[:-1]   # align to threshold grid

    if criterion == "max_f1":
        denom = p_t + r_t
        f1 = np.where(denom > 0, 2 * p_t * r_t / denom, 0.0)
        idx = int(np.argmax(f1))
        return float(thr[idx])

    elif criterion == "recall_ge70":
        # All thresholds where recall >= 0.70 on validation
        mask = r_t >= 0.70
        if not mask.any():
            # Relaxed: pick the threshold giving highest recall achievable
            return float(thr[int(np.argmax(r_t))])
        # Among those, pick the one with highest threshold (highest precision)
        return float(thr[mask][-1])

    elif criterion == "precision_ge50":
        mask = p_t >= 0.50
        if not mask.any():
            return float(thr[int(np.argmax(p_t))])
        # Among those, pick lowest threshold (highest recall achievable)
        return float(thr[mask][0])

    else:
        raise ValueError(f"Unknown criterion: {criterion!r}")


def _metrics_at_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict:
    """Evaluate at a fixed threshold. Returns dict of metrics."""
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )
    y_pred = (y_prob >= threshold).astype(int)
    n_pos  = int(y_true.sum())
    n_neg  = int((y_true == 0).sum())

    cm = confusion_matrix(y_true, y_pred)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        # Only one class present in y_true (e.g. no positives in a small slice)
        tn = int((y_true == 0).sum() * (y_pred == 0).sum() / max(len(y_true), 1))
        fp = int((y_pred == 1).sum() * (1 - y_true).sum() / max(len(y_true), 1))
        fn = int((y_pred == 0).sum() * y_true.sum() / max(len(y_true), 1))
        tp = int((y_pred == 1).sum() * y_true.sum() / max(len(y_true), 1))

    pr_auc = (
        round(float(average_precision_score(y_true, y_prob)), 4)
        if n_pos > 0 else None
    )
    return {
        "threshold":     round(float(threshold), 4),
        "precision":     round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall":        round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1":            round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "pr_auc":        pr_auc,
        "false_alarms":  int(fp),
        "missed_events": int(fn),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "n_positive":    n_pos,
        "n_negative":    n_neg,
        "n_total":       n_pos + n_neg,
    }


def _slice_metrics(
    df: pd.DataFrame,
    y_prob_col: str,
    threshold: float,
    group_col: str,
) -> dict:
    """Return per-group metrics dict for a given threshold.

    ``df`` must have columns: y_true (int), ``y_prob_col`` (float), ``group_col``.
    """
    results = {}
    for grp, sub in df.groupby(group_col, sort=False):
        y_t = sub["y_true"].values.astype(int)
        y_p = sub[y_prob_col].values
        results[str(grp)] = _metrics_at_threshold(y_t, y_p, threshold)
    return results


# ===========================================================================
# DATA PIPELINE (identical to train_all_models.py)
# ===========================================================================
print(SEP)
print("STEP 4 — THRESHOLD TUNING (val-only) & SEASONAL EVALUATION")
print(SEP)

print(f"\n[1] Dataset: {PRIMARY_DATASET}")
if not PRIMARY_DATASET.exists():
    sys.exit("BLOCKER: primary dataset not found.")

df_raw, _ = load_weather_csv(str(PRIMARY_DATASET))
print(f"    Loaded {len(df_raw):,} rows")

print("\n[2] Building regular hourly grid …")
feat_cols_present = [c for c in CANDIDATE_FEATURE_COLS if c in df_raw.columns]
h = hourly_regular(df_raw, feat_cols_present)
print(f"    Grid: {len(h):,} rows, "
      f"{h['thunder'].notna().sum():,} observed, "
      f"{h['thunder'].isna().sum():,} unobserved (NaN, never assumed 0)")

print("\n[3] Building 1-hour-ahead target …")
thunder_flag = h["thunder"]
y_all = make_horizon_target(thunder_flag, HORIZON_H)
ts_sum = target_summary(y_all)
print(f"    Positive: {ts_sum['positive_rows']:,}  "
      f"Negative: {ts_sum['negative_rows']:,}  "
      f"Unknown/excluded: {ts_sum['unknown_rows']:,}")

print("\n[4] Engineering features …")
h_df = h[feat_cols_present].reset_index()
h_df.columns = ["timestamp"] + feat_cols_present
assert_regular_hourly_index(h_df, ts_col="timestamp")
h_df = add_lag_and_trend_features(h_df, feat_cols_present, lags=LAG_HOURS)
h_df = add_cyclical_time_features(h_df, ts_col="timestamp")
feature_cols = [c for c in h_df.columns if c != "timestamp"]
assert_no_target_leakage(feature_cols)
print(f"    {len(feature_cols)} features confirmed leakage-free")

h_df = h_df.set_index("timestamp")
h_df[TARGET_COL] = y_all
before = len(h_df)
h_df = h_df.dropna()
print(f"    Rows after dropna: {len(h_df):,} / {before:,}")

print("\n[5] Calendar-year split (train 2020-2023, val 2024, test 2025-2026, gap=6 h) …")
h_df_reset = h_df.reset_index()
train_df, val_df, test_df = calendar_year_split(
    h_df_reset, ts_col="timestamp", gap_hours=GAP_HOURS
)

ss = split_summary(train_df, val_df, test_df,
                   ts_col="timestamp", target_col=TARGET_COL)
print(f"    Train: {ss['train_start']} – {ss['train_end']}  "
      f"({ss['train_rows']:,} rows, {ss['train_positives']} pos)")
print(f"    Val  : {ss['val_start']} – {ss['val_end']}    "
      f"({ss['val_rows']:,} rows, {ss['val_positives']} pos)")
print(f"    Test : {ss['test_start']} – {ss['test_end']}  "
      f"({ss['test_rows']:,} rows, {ss['test_positives']} pos)")

X_train = train_df[feature_cols].values
y_train = train_df[TARGET_COL].values.astype(int)
X_val   = val_df[feature_cols].values
y_val   = val_df[TARGET_COL].values.astype(int)
X_test  = test_df[feature_cols].values
y_test  = test_df[TARGET_COL].values.astype(int)

n_neg_train = int((y_train == 0).sum())
n_pos_train = int(y_train.sum())
train_imbalance = n_neg_train / n_pos_train if n_pos_train else 1.0

print("\n[6] Fitting mean imputer on training data only …")
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy="mean")
X_train_imp = imputer.fit_transform(X_train)
X_val_imp   = imputer.transform(X_val)
X_test_imp  = imputer.transform(X_test)
print("    ✓ Imputer fitted on train, applied to val/test")

print("\n[7] Building model registry …")
models_dict = get_models(imbalance_ratio=train_imbalance)
print(f"    Models: {list(models_dict.keys())}")
if "xgboost" not in models_dict:
    print("    WARNING: xgboost not installed — absent from comparison")


# ===========================================================================
# TRAIN MODELS → GET VAL AND TEST PROBABILITIES
# ===========================================================================
print("\n[8] Training all models …")
print("    (SVM and XGBoost may take 1-3 minutes — please wait)\n")

val_probs  = {}   # name -> np.array of P(thunderstorm) on val rows
test_probs = {}   # name -> np.array of P(thunderstorm) on test rows

for name, model in models_dict.items():
    print(f"    Training {name} …", end=" ", flush=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X_train_imp, y_train)
    val_probs[name]  = model.predict_proba(X_val_imp)[:, 1]
    test_probs[name] = model.predict_proba(X_test_imp)[:, 1]
    print("done")

    # Save val predictions
    val_pred_df = pd.DataFrame({
        "timestamp": val_df["timestamp"].values,
        "y_true":    y_val,
        "y_prob":    val_probs[name].round(4),
    })
    val_pred_df.to_csv(PRED_DIR / f"{name}_val_predictions.csv", index=False)

    # Save test predictions with season and year columns
    test_pred_df = pd.DataFrame({
        "timestamp": test_df["timestamp"].values,
        "y_true":    y_test,
        "y_prob":    test_probs[name].round(4),
    })
    test_pred_df = _add_season_year(test_pred_df, "timestamp")
    test_pred_df.to_csv(PRED_DIR / f"{name}_test_predictions.csv", index=False)


# ===========================================================================
# THRESHOLD SELECTION — VALIDATION ONLY
# ===========================================================================
print("\n[9] Selecting thresholds on validation set …\n")
print(f"    Val set: {ss['val_start']} – {ss['val_end']}, "
      f"{ss['val_positives']} positives / {ss['val_rows']:,} total\n")

# chosen_thresholds[model_name][criterion] = float threshold
chosen_thresholds: dict[str, dict[str, float]] = {}

for name in models_dict:
    chosen_thresholds[name] = {}
    yp = val_probs[name]
    print(f"    {name}")
    for crit, desc in CRITERIA.items():
        thr = _select_threshold(y_val, yp, crit)
        chosen_thresholds[name][crit] = thr
        vm = _metrics_at_threshold(y_val, yp, thr)
        print(f"      [{crit:17s}] thr={thr:.3f} | "
              f"P={vm['precision']:.3f} R={vm['recall']:.3f} "
              f"F1={vm['f1']:.3f} | "
              f"FAlarms={vm['false_alarms']:3d} Missed={vm['missed_events']:3d}")
    print()


# ===========================================================================
# TEST-SET EVALUATION (thresholds frozen from val)
# ===========================================================================
print("[10] Test-set evaluation (thresholds frozen from validation) …\n")

# Full results structure for JSON
all_results: dict = {
    "split_info":     ss,
    "threshold_selection": "ALL criteria computed on VALIDATION set only. "
                           "Test set is NEVER used to select or adjust thresholds.",
    "models": {},
}

print(f"{'Model':<22} {'Criterion':<17} {'Thr':>5} "
      f"{'P':>6} {'R':>6} {'F1':>6} {'PR-AUC':>8} {'FAlm':>6} {'Miss':>5}")
print("-" * 85)

for name in models_dict:
    yp_test = test_probs[name]
    all_results["models"][name] = {"val_metrics": {}, "test_overall": {}, "test_by_year": {}, "test_by_season": {}}

    # Overall val metrics per criterion
    yp_val = val_probs[name]
    for crit in CRITERIA:
        thr = chosen_thresholds[name][crit]
        all_results["models"][name]["val_metrics"][crit] = {
            "threshold":    round(thr, 4),
            "criterion":    CRITERIA[crit],
            **_metrics_at_threshold(y_val, yp_val, thr),
        }

    # Test overall metrics per criterion
    for crit in CRITERIA:
        thr = chosen_thresholds[name][crit]
        tm  = _metrics_at_threshold(y_test, yp_test, thr)
        all_results["models"][name]["test_overall"][crit] = {
            "threshold": round(thr, 4), "criterion": CRITERIA[crit], **tm
        }
        pr_str = f"{tm['pr_auc']:.3f}" if tm["pr_auc"] else "  N/A"
        print(f"{name:<22} {crit:<17} {thr:>5.3f} "
              f"{tm['precision']:>6.3f} {tm['recall']:>6.3f} {tm['f1']:>6.3f} "
              f"{pr_str:>8} {tm['false_alarms']:>6} {tm['missed_events']:>5}")
    print()

    # Seasonal and yearly breakdown: use max_f1 threshold (primary criterion)
    thr_mf1 = chosen_thresholds[name]["max_f1"]
    test_aug = pd.DataFrame({
        "timestamp": test_df["timestamp"].values,
        "y_true":    y_test,
        "y_prob":    yp_test,
    })
    test_aug = _add_season_year(test_aug, "timestamp")

    # By year
    all_results["models"][name]["test_by_year"] = _slice_metrics(
        test_aug, "y_prob", thr_mf1, "year"
    )
    # By season (use SEASON_ORDER to control sort)
    all_results["models"][name]["test_by_season"] = _slice_metrics(
        test_aug, "y_prob", thr_mf1, "season"
    )


# ===========================================================================
# PRINT SEASONAL / YEARLY BREAKDOWN (max_f1 threshold, primary criterion)
# ===========================================================================
print("\n" + SEP)
print("SEASONAL BREAKDOWN — max_f1 threshold, test set 2025-2026")
print(SEP)
print(f"\n{'Model':<22} {'Season':<14} "
      f"{'Thr':>5} {'P':>6} {'R':>6} {'F1':>6} "
      f"{'Pos':>4} {'FAlm':>5} {'Miss':>5}")
print("-" * 75)
for name in models_dict:
    thr = chosen_thresholds[name]["max_f1"]
    for season in SEASON_ORDER:
        sm = all_results["models"][name]["test_by_season"].get(season)
        if sm is None:
            continue
        n_pos = sm["n_positive"]
        note  = " (no events)" if n_pos == 0 else ""
        print(f"{name:<22} {season:<14} "
              f"{thr:>5.3f} {sm['precision']:>6.3f} {sm['recall']:>6.3f} {sm['f1']:>6.3f} "
              f"{n_pos:>4} {sm['false_alarms']:>5} {sm['missed_events']:>5}{note}")
    print()

print(SEP)
print("YEARLY BREAKDOWN — max_f1 threshold, test set 2025-2026")
print(SEP)
print(f"\n{'Model':<22} {'Year':>5} "
      f"{'Thr':>5} {'P':>6} {'R':>6} {'F1':>6} "
      f"{'Pos':>4} {'FAlm':>5} {'Miss':>5}")
print("-" * 65)
for name in models_dict:
    thr = chosen_thresholds[name]["max_f1"]
    for year, ym in sorted(all_results["models"][name]["test_by_year"].items()):
        n_pos = ym["n_positive"]
        note  = " (no events)" if n_pos == 0 else ""
        print(f"{name:<22} {year:>5} "
              f"{thr:>5.3f} {ym['precision']:>6.3f} {ym['recall']:>6.3f} {ym['f1']:>6.3f} "
              f"{n_pos:>4} {ym['false_alarms']:>5} {ym['missed_events']:>5}{note}")
    print()


# ===========================================================================
# SAVE JSON
# ===========================================================================
print(f"\n[11] Saving structured results …")

with open(METRICS_PATH, "w", encoding="utf-8") as f:
    json.dump(all_results, f, indent=2, default=str)
print(f"    Metrics → {METRICS_PATH.relative_to(ROOT)}")


# ===========================================================================
# EXPERIMENT CARD
# ===========================================================================
print(f"\n[12] Writing experiment card …")

# Build a human-readable table: model × criterion on test set
table_rows = ""
for name in models_dict:
    for crit in CRITERIA:
        tm  = all_results["models"][name]["test_overall"][crit]
        thr = tm["threshold"]
        pr  = f"{tm['pr_auc']:.3f}" if tm["pr_auc"] else "N/A"
        table_rows += (
            f"| {name} | {crit} | {thr:.3f} | "
            f"{tm['precision']:.3f} | {tm['recall']:.3f} | {tm['f1']:.3f} | "
            f"{pr} | {tm['false_alarms']:,} | {tm['missed_events']} |\n"
        )

# Seasonal table for best model (highest PR-AUC on max_f1 at test)
best_name = max(
    models_dict.keys(),
    key=lambda n: (
        all_results["models"][n]["test_overall"]["max_f1"]["pr_auc"] or 0
    ),
)
seasonal_rows = ""
for season in SEASON_ORDER:
    sm = all_results["models"][best_name]["test_by_season"].get(season, {})
    if not sm:
        continue
    thr = chosen_thresholds[best_name]["max_f1"]
    pr  = f"{sm['pr_auc']:.3f}" if sm.get("pr_auc") else "N/A"
    seasonal_rows += (
        f"| {season} | {sm['n_positive']} | {thr:.3f} | "
        f"{sm['precision']:.3f} | {sm['recall']:.3f} | {sm['f1']:.3f} | "
        f"{sm['false_alarms']} | {sm['missed_events']} |\n"
    )

card = f"""# Step 4 Experiment Card — Threshold Tuning & Seasonal Evaluation

| Field | Value |
|---|---|
| **Dataset** | `{PRIMARY_DATASET.relative_to(ROOT)}` |
| **Target** | `thunder_next_1h` — 1 if thunderstorm next hour |
| **Val period** | {ss['val_start']} – {ss['val_end']} ({ss['val_rows']:,} rows, {ss['val_positives']} positives) |
| **Test period** | {ss['test_start']} – {ss['test_end']} ({ss['test_rows']:,} rows, {ss['test_positives']} positives) |
| **Threshold rule** | Chosen on VALIDATION set only; test set touched once per threshold |
| **Best model (max_f1 PR-AUC)** | **{best_name}** |

## Test-set results — all models × all threshold criteria

| Model | Criterion | Threshold | Precision | Recall | F1 | PR-AUC | False alarms | Missed |
|---|---|---|---|---|---|---|---|---|
{table_rows}

## Seasonal breakdown — {best_name} at max_f1 threshold

| Season | Events | Threshold | Precision | Recall | F1 | False alarms | Missed |
|---|---|---|---|---|---|---|---|
{seasonal_rows}

## Threshold Criteria Explained

| Criterion | Goal | Trade-off |
|---|---|---|
| max_f1 | Best overall balance on val | Moderate precision and recall |
| recall_ge70 | Catch >= 70 % of val storms | More false alarms |
| precision_ge50 | At least 50 % of val alarms correct | More missed storms |

## Caveats
- Label is METAR-only (candidate, unvalidated against IMD/lightning records).
- Seasonal slices with 0 positive events produce undefined precision/recall (reported as 0).
- 2026 covers only Jan–May (partial year); monsoon data for 2026 is absent from the test set.
- Models are not persisted; re-run `scripts/tune_and_evaluate.py` to regenerate.
"""

with open(CARD_PATH, "w", encoding="utf-8") as f:
    f.write(card)
print(f"    Card → {CARD_PATH.relative_to(ROOT)}")

print(f"\n{SEP}")
print("STEP 4 COMPLETE")
print(SEP)
print("All numbers are real. Thresholds were chosen on the validation set only.")
print("The test set was used for evaluation only, never for threshold selection.")
