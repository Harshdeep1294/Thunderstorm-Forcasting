"""
Model v2 Pipeline — 46 Option A features + 4 issue-time thunder-state features.

Features (50 total; visibility_m remains excluded):
  * 46 existing Option A features (6 base met vars × 7 + 4 cyclical time)
  * 4 issue-time thunder-state features strictly known at <= t:
      - thunder_now
      - thunder_lag1h
      - thunder_lag3h
      - hours_since_last_thunder (capped at 168 h)

Strict rules preserved:
  * Never touches data/raw/, reports/baseline_lr_metrics.json, or
    reports/baseline_lr_predictions.csv.
  * Unobserved hours remain NaN, never coerced to 0.
  * Rain codes never used as thunderstorm proxy.
  * Imputers and scalers fit strictly on training split (2020-2023).
  * Thresholds tuned strictly on validation split (2024).
  * Held-out test split (2025 to 2026-10-18) touched once per final model.
  * Compares Model v2 against 1-h Persistence and archived Option A v1
    (reports/option_a_v1_persistence_ci_events.json).

Run from project root:
    .venv\\Scripts\\python.exe scripts/train_v2_pipeline.py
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

from thunderstorm.analysis import hourly_regular                               # noqa: E402
from thunderstorm.config import PRIMARY_DATASET, REPORTS, SEASONS, SEASON_ORDER  # noqa: E402
from thunderstorm.data_loader import load_weather_csv                          # noqa: E402
from thunderstorm.future.evaluation import (                                   # noqa: E402
    assign_event_preserving_day_blocks,
    block_bootstrap_confidence_intervals,
    calendar_year_split,
    evaluate_events,
    hourly_classification_metrics,
    persistence_predictions,
    split_summary,
)
from thunderstorm.future.features import (                                     # noqa: E402
    ISSUE_TIME_THUNDER_FEATURES,
    add_cyclical_time_features,
    add_issue_time_thunder_features,
    add_lag_and_trend_features,
    assert_no_target_leakage,
    assert_regular_hourly_index,
)
from thunderstorm.future.models import get_models                                # noqa: E402
from thunderstorm.future.targets import make_horizon_target, target_summary    # noqa: E402

HORIZON_H = 1
TARGET_COL = f"thunder_next_{HORIZON_H}h"
GAP_HOURS = 6
QUIET_HOURS = 3
N_BOOTSTRAP = 1000
RANDOM_SEED = 42
CAP_HOURS = 168

OPTION_A_COLS = [
    "temperature_c",
    "dew_point_c",
    "humidity_pct",
    "pressure_hpa",
    "wind_speed_kmh",
    "wind_direction_deg",
]
LAG_HOURS = (1, 3, 6)
EXPECTED_N_FEATURES = 50   # 46 Option A + 4 issue-time thunder features

PRED_DIR3 = REPORTS / "model_comparison_predictions"
PRED_DIR4 = REPORTS / "step4_predictions"
SHAP_DIR  = REPORTS / "shap"
for d in (REPORTS, PRED_DIR3, PRED_DIR4, SHAP_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEP = "=" * 76


def _best_threshold(y_true: np.ndarray, y_prob: np.ndarray, criterion: str = "max_f1", target_val: float = 0.70) -> float:
    from sklearn.metrics import precision_recall_curve
    if int(y_true.sum()) == 0:
        return 0.5
    p, r, thr = precision_recall_curve(y_true, y_prob)
    p_, r_ = p[:-1], r[:-1]
    if criterion == "max_f1":
        with np.errstate(divide="ignore", invalid="ignore"):
            f1 = np.where((p_ + r_) > 0, 2.0 * p_ * r_ / (p_ + r_), 0.0)
        return float(thr[int(np.argmax(f1))])
    if criterion == "recall_ge70":
        ok = np.where(r_ >= target_val)[0]
        return float(thr[ok[-1]]) if len(ok) else float(thr[0])
    if criterion == "precision_ge50":
        ok = np.where(p_ >= 0.50)[0]
        return float(thr[ok[0]]) if len(ok) else float(thr[-1])
    return 0.5


def _seasonal_breakdown(timestamps, y_true, y_pred, y_prob):
    df = pd.DataFrame({
        "ts": pd.to_datetime(timestamps),
        "y_true": y_true,
        "y_pred": y_pred,
        "y_prob": y_prob,
    })
    df["season"] = df["ts"].dt.month.map(lambda m: SEASONS.get(m, "Unknown"))
    df["year"]   = df["ts"].dt.year
    seasonal = {}
    for season in SEASON_ORDER:
        sub = df[df["season"] == season]
        if len(sub) == 0:
            seasonal[season] = {"n_rows": 0, "n_positive": 0}
            continue
        m = hourly_classification_metrics(sub["y_true"].values, sub["y_pred"].values, sub["y_prob"].values)
        m["n_rows"] = len(sub)
        seasonal[season] = m
    yearly = {}
    for yr in sorted(df["year"].unique()):
        sub = df[df["year"] == yr]
        m = hourly_classification_metrics(sub["y_true"].values, sub["y_pred"].values, sub["y_prob"].values)
        m["n_rows"] = len(sub)
        yearly[str(yr)] = m
    return seasonal, yearly


def prepare_v2_splits() -> dict:
    """Load dataset, build 50 Model v2 features, and return chronological splits."""
    if not PRIMARY_DATASET.exists():
        raise FileNotFoundError(f"Primary dataset not found at {PRIMARY_DATASET}")

    df_raw, _ = load_weather_csv(str(PRIMARY_DATASET))
    feat_cols_present = [c for c in OPTION_A_COLS if c in df_raw.columns]
    h = hourly_regular(df_raw, feat_cols_present)
    thunder_flag = h["thunder"]
    y_all = make_horizon_target(thunder_flag, HORIZON_H)
    ts_sum = target_summary(y_all)

    h_df = h[feat_cols_present].reset_index()
    h_df.columns = ["timestamp"] + feat_cols_present
    assert_regular_hourly_index(h_df, ts_col="timestamp")

    h_df = add_lag_and_trend_features(h_df, feat_cols_present, lags=LAG_HOURS)
    h_df = add_cyclical_time_features(h_df, ts_col="timestamp")
    h_df = add_issue_time_thunder_features(
        h_df, thunder_flag, ts_col="timestamp", cap_hours=CAP_HOURS
    )

    feature_cols = [c for c in h_df.columns if c != "timestamp"]
    vis_bad = [c for c in feature_cols if "visibility" in c.lower()]
    if vis_bad:
        raise ValueError(f"Visibility columns present in Model v2 features: {vis_bad}")

    assert_no_target_leakage(feature_cols, allow_issue_time_thunder=True)
    if len(feature_cols) != EXPECTED_N_FEATURES:
        raise ValueError(f"Expected {EXPECTED_N_FEATURES} features, got {len(feature_cols)}")

    h_df = h_df.set_index("timestamp")
    h_df[TARGET_COL] = y_all
    before = len(h_df)
    h_df = h_df.dropna()

    h_reset = h_df.reset_index()
    h_reset.columns = ["timestamp"] + list(h_reset.columns[1:])
    train_df, val_df, test_df = calendar_year_split(
        h_reset, ts_col="timestamp", gap_hours=GAP_HOURS
    )
    ss = split_summary(train_df, val_df, test_df, ts_col="timestamp", target_col=TARGET_COL)
    return {
        "thunder_flag": thunder_flag,
        "target_summary": ts_sum,
        "feature_cols": feature_cols,
        "n_rows_before_dropna": before,
        "n_rows_after_dropna": len(h_df),
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "split_summary": ss,
    }


def main() -> None:
    print(SEP)
    print("MODEL v2 PIPELINE — 46 Option A + 4 Issue-Time Thunder Features (50 total)")
    print(SEP)

    try:
        prep = prepare_v2_splits()
    except FileNotFoundError as exc:
        sys.exit(f"BLOCKER: {exc}")

    thunder_flag = prep["thunder_flag"]
    ts_sum = prep["target_summary"]
    feature_cols = prep["feature_cols"]
    n_feat = len(feature_cols)
    before = prep["n_rows_before_dropna"]
    train_df, val_df, test_df = prep["train_df"], prep["val_df"], prep["test_df"]
    ss = prep["split_summary"]

    print(f"\n[1] Grid rows: {len(thunder_flag):,} | Target pos={ts_sum['positive_rows']:,} "
          f"neg={ts_sum['negative_rows']:,} unknown={ts_sum['unknown_rows']:,}")
    print(f"[2] Features built: {n_feat} (expected {EXPECTED_N_FEATURES})")
    print(f"[3] Rows after dropna: {prep['n_rows_after_dropna']:,} / {before:,} "
          f"(dropped {before - prep['n_rows_after_dropna']:,})")
    print(f"[4] Split: Train={ss['train_rows']:,} ({ss['train_positives']} pos) | "
          f"Val={ss['val_rows']:,} ({ss['val_positives']} pos) | "
          f"Test={ss['test_rows']:,} ({ss['test_positives']} pos) "
          f"[{ss['test_start']} -> {ss['test_end']}]")

    X_train = train_df[feature_cols].values
    y_train = train_df[TARGET_COL].to_numpy(dtype=int)
    X_val   = val_df[feature_cols].values
    y_val   = val_df[TARGET_COL].to_numpy(dtype=int)
    X_test  = test_df[feature_cols].values
    y_test  = test_df[TARGET_COL].to_numpy(dtype=int)
    ts_test = pd.DatetimeIndex(test_df["timestamp"])

    n_neg_train = int((y_train == 0).sum())
    n_pos_train = int(y_train.sum())
    train_imbalance = n_neg_train / n_pos_train if n_pos_train else 1.0

    # 4. Fit mean imputer strictly on training split
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy="mean")
    X_train_imp = imputer.fit_transform(X_train)
    X_val_imp   = imputer.transform(X_val)
    X_test_imp  = imputer.transform(X_test)

    # 5. Train models and freeze validation-selected thresholds
    models_dict = get_models(imbalance_ratio=train_imbalance, random_state=RANDOM_SEED)
    trained_info: dict[str, dict] = {}
    p3_results: dict[str, dict] = {}
    p4_results: dict[str, dict] = {}

    from sklearn.metrics import f1_score, precision_score, recall_score

    CRITERIA = {
        "max_f1":         ("max_f1",         None),
        "recall_ge70":    ("recall_ge70",    0.70),
        "precision_ge50": ("precision_ge50", 0.50),
    }

    # Persistence baseline on exact same test split
    y_pers = persistence_predictions(thunder_flag, ts_test, allow_nan=False)
    pd.DataFrame({
        "timestamp": ts_test,
        "y_true": y_test,
        "y_pred": y_pers,
        "y_prob": np.nan,
    }).to_csv(PRED_DIR3 / "persistence_predictions.csv", index=False)

    pers_hour = hourly_classification_metrics(y_test, y_pers, None)
    pers_hour.update(val_threshold_used=None, val_precision=None, val_recall=None, val_f1=None)
    p3_results["persistence"] = pers_hour

    print("\n[5] Training Model v2 classifiers …")
    for name, model in models_dict.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X_train_imp, y_train)

        y_val_prob  = model.predict_proba(X_val_imp)[:, 1]
        y_test_prob = model.predict_proba(X_test_imp)[:, 1]

        # Threshold tuning (val only) for Step 3 & Step 4
        thr_f1 = _best_threshold(y_val, y_val_prob, "max_f1")
        y_val_pred = (y_val_prob >= thr_f1).astype(int)
        vp = float(precision_score(y_val, y_val_pred, zero_division=0))
        vr = float(recall_score(y_val, y_val_pred, zero_division=0))
        vf = float(f1_score(y_val, y_val_pred, zero_division=0))

        y_test_pred = (y_test_prob >= thr_f1).astype(int)
        test_m = hourly_classification_metrics(y_test, y_test_pred, y_test_prob)
        test_m["val_threshold_used"] = round(thr_f1, 4)
        test_m["val_precision"] = round(vp, 4)
        test_m["val_recall"] = round(vr, 4)
        test_m["val_f1"] = round(vf, 4)
        p3_results[name] = test_m

        trained_info[name] = {
            "model": model,
            "val_threshold": thr_f1,
            "y_val_prob": y_val_prob,
            "y_test_prob": y_test_prob,
            "y_test_pred": y_test_pred,
        }

        pd.DataFrame({
            "timestamp": ts_test,
            "y_true": y_test,
            "y_pred": y_test_pred,
            "y_prob": y_test_prob.round(4),
        }).to_csv(PRED_DIR3 / f"{name}_predictions.csv", index=False)

        # Step 4 criteria
        crit_res = {}
        for crit_key, (crit, tval) in CRITERIA.items():
            thr = _best_threshold(y_val, y_val_prob, crit, tval or 0.70)
            y_tp = (y_test_prob >= thr).astype(int)
            tm = hourly_classification_metrics(y_test, y_tp, y_test_prob)
            seasonal, yearly = _seasonal_breakdown(ts_test, y_test, y_tp, y_test_prob)
            crit_res[crit_key] = {
                "val_threshold": round(thr, 6),
                "selection_criterion": crit_key,
                "test_metrics": tm,
                "seasonal_breakdown": seasonal,
                "yearly_breakdown": yearly,
            }
        p4_results[name] = {"thresholds": crit_res}

        # Save Step 4 prediction CSVs
        pd.DataFrame({
            "timestamp": val_df["timestamp"].values,
            "y_true": y_val,
            "y_prob": y_val_prob.round(4),
        }).to_csv(PRED_DIR4 / f"{name}_val_predictions.csv", index=False)

        out4 = test_df[["timestamp"]].copy()
        out4["y_true"] = y_test
        out4["y_pred"] = y_test_pred
        out4["y_prob"] = y_test_prob.round(4)
        out4["season"] = out4["timestamp"].dt.month.map(lambda m: SEASONS.get(m, "Unknown"))
        out4["year"]   = out4["timestamp"].dt.year
        out4.to_csv(PRED_DIR4 / f"{name}_test_predictions.csv", index=False)

        print(f"    {name:<20} Val(thr={thr_f1:.3f}) F1={vf:.3f} | "
              f"Test P={test_m['precision']:.3f} R={test_m['recall']:.3f} "
              f"F1={test_m['f1']:.3f} PR-AUC={test_m['pr_auc']:.3f} "
              f"FA={test_m['false_alarms']} Miss={test_m['missed_events']}")

    # Naive baseline
    naive_m = hourly_classification_metrics(y_test, np.zeros_like(y_test), np.zeros(len(y_test), dtype=float))
    naive_m.update(val_threshold_used=None, val_precision=0.0, val_recall=0.0, val_f1=0.0)
    p3_results["naive_all_negative"] = naive_m

    # 6. Event-level metrics + 1,000-replicate block-bootstrap CIs
    print(f"\n[6] Event-level evaluation & {N_BOOTSTRAP}-replicate block-bootstrap CIs …")
    block_ids = assign_event_preserving_day_blocks(
        ts_test, y_test, horizon_h=HORIZON_H, quiet_hours=QUIET_HOURS
    )
    n_blocks = int(len(np.unique(block_ids)))

    eval_inputs: dict[str, tuple[np.ndarray, np.ndarray | None]] = {
        "persistence": (y_pers, None),
    }
    for name, info in trained_info.items():
        eval_inputs[name] = (info["y_test_pred"], info["y_test_prob"])
    eval_inputs["naive_all_negative"] = (
        np.zeros_like(y_test),
        np.zeros(len(y_test), dtype=float),
    )

    ev_ci_results: dict[str, dict] = {}
    for name, (yp, yprob) in eval_inputs.items():
        ev_strict = evaluate_events(
            ts_test, y_test, yp,
            horizon_h=HORIZON_H, quiet_hours=QUIET_HOURS, lead_tolerance_h=0,
        )
        ev_lead2h = evaluate_events(
            ts_test, y_test, yp,
            horizon_h=HORIZON_H, quiet_hours=QUIET_HOURS, lead_tolerance_h=2,
        )
        boot = block_bootstrap_confidence_intervals(
            ts_test, y_test, yp, yprob,
            n_bootstrap=N_BOOTSTRAP, ci=0.95, random_state=RANDOM_SEED,
            horizon_h=HORIZON_H, quiet_hours=QUIET_HOURS, lead_tolerance_h=0,
            block_ids=block_ids,
        )
        ev_ci_results[name] = {
            "hour_level": hourly_classification_metrics(y_test, yp, yprob),
            "event_level_strict": ev_strict,
            "event_level_lead2h": ev_lead2h,
            "bootstrap_95ci": boot["metrics"],
        }

    # 7. Save model_comparison_metrics.json, step4_threshold_analysis.json, step3_persistence_ci_events.json
    metrics_p3 = {
        "experiment": "Model v2 — Multi-model comparison (Option A + 4 issue-time thunder features)",
        "option_a_note": "visibility_m excluded; 4 issue-time thunder features (<= t) added — 50 features total",
        "dataset": str(PRIMARY_DATASET.relative_to(ROOT)),
        "horizon_h": HORIZON_H,
        "features": feature_cols,
        "n_features": n_feat,
        "issue_time_thunder_features": list(ISSUE_TIME_THUNDER_FEATURES),
        "hours_since_last_thunder_cap_h": CAP_HOURS,
        "excluded_features": [
            "visibility_m (and all lag/change derivatives)",
            "precipitation_mm", "wind_gust_kmh",
            "thunder (raw column)", "present_weather",
        ],
        "split_strategy": "calendar_year (train 2020-2023, val 2024, test 2025-2026)",
        "gap_hours": GAP_HOURS,
        "split_dates": ss,
        "train_imbalance_neg_pos": round(train_imbalance, 1),
        "threshold_selection": "Best F1 on validation PR curve; test touched once",
        "positive_hit_note": (
            "A positive hit means correctly predicting thunder occurrence in the next hour (t+1h), "
            "where labels are derived from METAR present_weather TS* codes and are not yet "
            "independently validated against IMD or lightning network data."
        ),
        "results": p3_results,
        "important_caveats": [
            "Model v2 includes 4 issue-time thunder-state features strictly at <= t.",
            "visibility_m remains excluded due to 67-97% missingness in Apr-Oct 2026.",
            "Thunderstorm label is METAR-only (not independently validated against IMD/lightning).",
            "Unobserved hours remain NaN, never assumed 0.",
            "Rain codes are NEVER used as thunderstorm proxy.",
        ],
    }
    with open(REPORTS / "model_comparison_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics_p3, f, indent=2, default=str)

    with open(REPORTS / "step4_threshold_analysis.json", "w", encoding="utf-8") as f:
        json.dump(p4_results, f, indent=2, default=str)

    ev_payload = {
        "experiment": "Model v2 — Persistence, Event-Level Evaluation & Block-Bootstrap CIs",
        "dataset": str(PRIMARY_DATASET.relative_to(ROOT)),
        "horizon_h": HORIZON_H,
        "n_features": n_feat,
        "test_split": {
            "start": str(ts_test.min()),
            "end": str(ts_test.max()),
            "n_rows": int(len(test_df)),
            "n_positive_hours": int(y_test.sum()),
            "n_true_storm_events": ev_ci_results["random_forest"]["event_level_strict"]["n_events"],
            "n_bootstrap_blocks": n_blocks,
        },
        "definitions": {
            "positive_hit_meaning": metrics_p3["positive_hit_note"],
            "bootstrap_ci": f"Event-preserving calendar-day block bootstrap ({N_BOOTSTRAP} replicates, 95% CI, seed={RANDOM_SEED}, {n_blocks} blocks).",
        },
        "results": ev_ci_results,
    }
    with open(REPORTS / "step3_persistence_ci_events.json", "w", encoding="utf-8") as f:
        json.dump(ev_payload, f, indent=2)

    # 8. Side-by-side comparison vs archived Option A v1
    v1_path = REPORTS / "option_a_v1_persistence_ci_events.json"
    v1_data = json.loads(v1_path.read_text(encoding="utf-8")) if v1_path.exists() else None
    comp_rows = {}
    for name in ("persistence", "logistic_regression", "random_forest", "svm_linear", "xgboost", "naive_all_negative"):
        v2_entry = ev_ci_results[name]
        v1_entry = v1_data["results"].get(name) if v1_data else None
        comp_rows[name] = {
            "v1_option_a_46feat": v1_entry,
            "v2_issue_time_50feat": v2_entry,
        }
    with open(REPORTS / "v2_vs_v1_comparison.json", "w", encoding="utf-8") as f:
        json.dump({
            "test_split": ev_payload["test_split"],
            "v1_n_features": 46,
            "v2_n_features": n_feat,
            "comparison": comp_rows,
        }, f, indent=2)

    # 9. Print clean side-by-side comparison summary
    print("\n--- SIDE-BY-SIDE: PERSISTENCE vs OPTION A v1 (46 feat) vs MODEL v2 (50 feat) ---")
    print(f"{'Model':<22} | {'v1 F1 [CI]':<21} | {'v2 F1 [CI]':<21} | {'v1 PRAUC':>8} | {'v2 PRAUC':>8} | {'v1 OnsetR':>9} | {'v2 OnsetR':>9}")
    print("-" * 112)
    for name in ("persistence", "logistic_regression", "random_forest", "svm_linear", "xgboost"):
        v2_ci = ev_ci_results[name]["bootstrap_95ci"]
        v2_f1 = f"{v2_ci['f1']['point']:.3f} [{v2_ci['f1']['ci_low']:.3f},{v2_ci['f1']['ci_high']:.3f}]"
        v2_pa = f"{v2_ci['pr_auc']['point']:.4f}" if v2_ci["pr_auc"]["point"] is not None else "     N/A"
        v2_or = f"{ev_ci_results[name]['event_level_strict']['onset_hit_rate']:.4f}"

        if v1_data and name in v1_data["results"]:
            v1_ci = v1_data["results"][name]["bootstrap_95ci"]
            v1_f1 = f"{v1_ci['f1']['point']:.3f} [{v1_ci['f1']['ci_low']:.3f},{v1_ci['f1']['ci_high']:.3f}]"
            v1_pa = f"{v1_ci['pr_auc']['point']:.4f}" if v1_ci["pr_auc"]["point"] is not None else "     N/A"
            v1_or = f"{v1_data['results'][name]['event_level_strict']['onset_hit_rate']:.4f}"
        else:
            v1_f1, v1_pa, v1_or = "N/A", "N/A", "N/A"
        print(f"{name:<22} | {v1_f1:<21} | {v2_f1:<21} | {v1_pa:>8} | {v2_pa:>8} | {v1_or:>9} | {v2_or:>9}")

    # 10. Recompute SHAP on Model v2 (keeps reports/shap/ aligned with Model v2)
    try:
        import shap
        rng = np.random.default_rng(RANDOM_SEED)
        bg_idx = rng.choice(len(X_train_imp), size=min(500, len(X_train_imp)), replace=False)
        te_idx = rng.choice(len(X_test_imp), size=min(200, len(X_test_imp)), replace=False)
        X_bg = X_train_imp[bg_idx]
        X_te = X_test_imp[te_idx]

        all_global = {}
        shap_meta = {}
        print("\n[7] Computing SHAP values for Model v2 …")
        for name, info in trained_info.items():
            model = info["model"]
            if name in ("xgboost", "random_forest"):
                exp_type = "TreeExplainer"
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    exp = shap.TreeExplainer(model, data=X_bg, feature_perturbation="interventional")
                    sv_out = exp(X_te, check_additivity=False)
                sv = sv_out.values
                if sv.ndim == 3:
                    sv = sv[:, :, 1]
            elif name == "logistic_regression":
                exp_type = "LinearExplainer (LR)"
                scaler = model.steps[0][1]
                step = model.steps[-1][1]
                exp = shap.LinearExplainer(step, scaler.transform(X_bg), feature_perturbation="interventional")
                sv = exp.shap_values(scaler.transform(X_te))
                if isinstance(sv, list):
                    sv = sv[1] if len(sv) > 1 else sv[0]
                sv = np.array(sv)
            else:
                exp_type = "LinearExplainer (inner LinearSVC — approx)"
                scaler = model.steps[0][1]
                calib = model.steps[-1][1]
                inner = calib.calibrated_classifiers_[0].estimator
                exp = shap.LinearExplainer(inner, scaler.transform(X_bg), feature_perturbation="interventional")
                sv = exp.shap_values(scaler.transform(X_te))
                if isinstance(sv, list):
                    sv = sv[1] if len(sv) > 1 else sv[0]
                sv = np.array(sv)

            mean_abs = np.abs(np.asarray(sv)).mean(axis=0)
            ranked = sorted(zip(feature_cols, mean_abs.tolist()), key=lambda x: x[1], reverse=True)
            all_global[name] = ranked
            shap_meta[name] = {"explainer": exp_type, "top5_features": [f for f, _ in ranked[:5]]}
            with open(SHAP_DIR / f"global_importance_{name}.json", "w", encoding="utf-8") as f:
                json.dump({
                    "model": name,
                    "explainer_type": exp_type,
                    "model_version": "v2 (50 features: Option A + 4 issue-time thunder)",
                    "n_background_samples": int(X_bg.shape[0]),
                    "n_explain_samples": int(X_te.shape[0]),
                    "mean_abs_shap_ranking": [
                        {"rank": i + 1, "feature": feat, "mean_abs_shap": round(val, 6)}
                        for i, (feat, val) in enumerate(ranked)
                    ],
                }, f, indent=2)
            print(f"    {name:<20} top5={shap_meta[name]['top5_features']}")

        imap: dict[str, dict] = {}
        for name, ranked in all_global.items():
            for feat, val in ranked:
                imap.setdefault(feat, {})[name] = round(val, 6)
        mnames = list(all_global.keys())
        csv_rows = []
        for feat, vals in imap.items():
            row = {"feature": feat}
            row.update({m: vals.get(m, 0.0) for m in mnames})
            csv_rows.append(row)
        csv_rows.sort(key=lambda r: sum(r.get(m, 0.0) for m in mnames) / max(len(mnames), 1), reverse=True)
        pd.DataFrame(csv_rows).to_csv(SHAP_DIR / "global_importance_all_models.csv", index=False)
        with open(SHAP_DIR / "shap_summary_stats.json", "w", encoding="utf-8") as f:
            json.dump({
                "shap_version": shap.__version__,
                "model_version": "v2 (Option A + 4 issue-time thunder features)",
                "n_features": n_feat,
                "feature_names": feature_cols,
                "models": shap_meta,
            }, f, indent=2)
    except ImportError:
        print("WARNING: shap not installed — skipped SHAP update.")

    print(f"\n{SEP}")
    print("MODEL v2 PIPELINE COMPLETE")
    print(SEP)


if __name__ == "__main__":
    main()
