"""
Evaluate Persistence Baseline, Event-Level Metrics, and Block-Bootstrap CIs
on the exact same Option A held-out test split (2025-01-01 to 2026-10-18).

Never modifies data/raw/, reports/baseline_lr_metrics.json, or
reports/baseline_lr_predictions.csv.

Outputs:
  reports/model_comparison_predictions/persistence_predictions.csv
  reports/step3_persistence_ci_events.json
  reports/model_comparison_metrics.json  (adds persistence + links event/CI summary)

Run from project root:
    .venv\\Scripts\\python.exe scripts/evaluate_persistence_ci_events.py
"""
from __future__ import annotations

import json
import sys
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
from thunderstorm.config import PRIMARY_DATASET, REPORTS                       # noqa: E402
from thunderstorm.data_loader import load_weather_csv                          # noqa: E402
from thunderstorm.future.evaluation import (                                   # noqa: E402
    assign_event_preserving_day_blocks,
    block_bootstrap_confidence_intervals,
    calendar_year_split,
    evaluate_events,
    hourly_classification_metrics,
    persistence_predictions,
)
from thunderstorm.future.features import (                                     # noqa: E402
    add_cyclical_time_features,
    add_lag_and_trend_features,
)
from thunderstorm.future.targets import make_horizon_target                    # noqa: E402

HORIZON_H = 1
TARGET_COL = f"thunder_next_{HORIZON_H}h"
GAP_HOURS = 6
QUIET_HOURS = 3
N_BOOTSTRAP = 1000
RANDOM_SEED = 42

OPTION_A_COLS = [
    "temperature_c", "dew_point_c", "humidity_pct",
    "pressure_hpa", "wind_speed_kmh", "wind_direction_deg",
]
LAG_HOURS = (1, 3, 6)

PRED_DIR = REPORTS / "model_comparison_predictions"
MODEL_ORDER = [
    "persistence",
    "logistic_regression",
    "random_forest",
    "svm_linear",
    "xgboost",
    "naive_all_negative",
]

SEP = "=" * 76


def main() -> None:
    print(SEP)
    print("PERSISTENCE BASELINE, EVENT-LEVEL METRICS & BLOCK-BOOTSTRAP CIs")
    print(SEP)

    # 1. Rebuild exact Option A test split & regular-grid thunder flag
    df_raw, _ = load_weather_csv(str(PRIMARY_DATASET))
    feat_cols = [c for c in OPTION_A_COLS if c in df_raw.columns]
    h = hourly_regular(df_raw, feat_cols)
    thunder_flag = h["thunder"]
    y_all = make_horizon_target(thunder_flag, HORIZON_H)

    h_df = h[feat_cols].reset_index()
    h_df.columns = ["timestamp"] + feat_cols
    h_df = add_lag_and_trend_features(h_df, feat_cols, lags=LAG_HOURS)
    h_df = add_cyclical_time_features(h_df, ts_col="timestamp")
    h_df = h_df.set_index("timestamp")
    h_df[TARGET_COL] = y_all
    h_df = h_df.dropna()

    h_reset = h_df.reset_index()
    h_reset.columns = ["timestamp"] + list(h_reset.columns[1:])
    _, _, test_df = calendar_year_split(h_reset, ts_col="timestamp", gap_hours=GAP_HOURS)

    test_ts = pd.DatetimeIndex(test_df["timestamp"])
    y_true_split = test_df[TARGET_COL].to_numpy(dtype=int)
    print(
        f"\n[1] Held-out test split: {len(test_df):,} rows "
        f"({test_ts.min()} -> {test_ts.max()}), {int(y_true_split.sum())} positives"
    )

    # 2. Persistence baseline ("prior hour had thunder")
    y_pers = persistence_predictions(thunder_flag, test_ts, allow_nan=False)
    pers_path = PRED_DIR / "persistence_predictions.csv"
    pd.DataFrame({
        "timestamp": test_ts,
        "y_true":    y_true_split,
        "y_pred":    y_pers,
        "y_prob":    np.nan,   # deterministic binary rule; no continuous probability score
    }).to_csv(pers_path, index=False)
    print(f"[2] Persistence baseline: {int(y_pers.sum())} positive predictions "
          f"(saved -> {pers_path.relative_to(ROOT)})")

    # 3. Load ML model predictions and verify exact alignment
    model_preds: dict[str, tuple[np.ndarray, np.ndarray | None]] = {
        "persistence": (y_pers, None),
        "naive_all_negative": (
            np.zeros_like(y_true_split),
            np.zeros(len(y_true_split), dtype=float),
        ),
    }

    for name in ("logistic_regression", "random_forest", "svm_linear", "xgboost"):
        csv_path = PRED_DIR / f"{name}_predictions.csv"
        df_p = pd.read_csv(csv_path)
        p_ts = pd.DatetimeIndex(pd.to_datetime(df_p["timestamp"]))
        p_yt = df_p["y_true"].to_numpy(dtype=int)
        if len(df_p) != len(test_df) or not (p_ts == test_ts).all() or not np.array_equal(p_yt, y_true_split):
            sys.exit(f"BLOCKER: prediction alignment mismatch for {name} in {csv_path}")
        model_preds[name] = (
            df_p["y_pred"].to_numpy(dtype=int),
            df_p["y_prob"].to_numpy(dtype=float),
        )
    print("[3] Verified exact row/timestamp/y_true alignment for all 4 ML models.")

    # 4. Shared event-preserving calendar-day blocks for paired bootstrap CIs
    block_ids = assign_event_preserving_day_blocks(
        test_ts, y_true_split, horizon_h=HORIZON_H, quiet_hours=QUIET_HOURS
    )
    n_blocks = int(len(np.unique(block_ids)))
    print(f"[4] Block bootstrap: {N_BOOTSTRAP} replicates over {n_blocks} "
          f"event-preserving day clusters (seed={RANDOM_SEED}).")

    # 5. Evaluate every model
    results_out: dict[str, dict] = {}
    for name in MODEL_ORDER:
        yp, yprob = model_preds[name]
        hourly = hourly_classification_metrics(y_true_split, yp, yprob)
        events_strict = evaluate_events(
            test_ts, y_true_split, yp,
            horizon_h=HORIZON_H, quiet_hours=QUIET_HOURS, lead_tolerance_h=0,
        )
        events_lead2h = evaluate_events(
            test_ts, y_true_split, yp,
            horizon_h=HORIZON_H, quiet_hours=QUIET_HOURS, lead_tolerance_h=2,
        )
        boot = block_bootstrap_confidence_intervals(
            test_ts, y_true_split, yp, yprob,
            n_bootstrap=N_BOOTSTRAP, ci=0.95, random_state=RANDOM_SEED,
            horizon_h=HORIZON_H, quiet_hours=QUIET_HOURS, lead_tolerance_h=0,
            block_ids=block_ids,
        )
        results_out[name] = {
            "hour_level": hourly,
            "event_level_strict": events_strict,
            "event_level_lead2h": events_lead2h,
            "bootstrap_95ci": boot["metrics"],
        }

    # Print formatted tables
    print("\n--- HOUR-LEVEL METRICS (Test 2025-01-01 to 2026-10-18, 199 positive hours) ---")
    print(f"{'Model':<22} {'P':>7} {'R':>7} {'F1':>7} {'PR-AUC':>8} {'FA':>6} {'Missed':>7}")
    print("-" * 68)
    for name in MODEL_ORDER:
        h_m = results_out[name]["hour_level"]
        pa = f"{h_m['pr_auc']:.4f}" if h_m["pr_auc"] is not None else "   N/A"
        print(
            f"{name:<22} {h_m['precision']:>7.4f} {h_m['recall']:>7.4f} "
            f"{h_m['f1']:>7.4f} {pa:>8} {h_m['false_alarms']:>6} {h_m['missed_events']:>7}"
        )

    print("\n--- EVENT-LEVEL METRICS (67 true storm spells, quiet_hours=3h, strict overlap) ---")
    print(f"{'Model':<22} {'EvP':>7} {'EvR':>7} {'EvF1':>7} {'Hits':>5} {'Miss':>5} {'OnsetR':>7} {'FA_Ep':>6} {'Offset(h)':>10}")
    print("-" * 82)
    for name in MODEL_ORDER:
        e_m = results_out[name]["event_level_strict"]
        off = f"{e_m['mean_detection_offset_hours']:+.2f}" if e_m["mean_detection_offset_hours"] is not None else "    N/A"
        print(
            f"{name:<22} {e_m['event_precision']:>7.4f} {e_m['event_recall']:>7.4f} "
            f"{e_m['event_f1']:>7.4f} {e_m['event_hits']:>5} {e_m['event_misses']:>5} "
            f"{e_m['onset_hit_rate']:>7.4f} {e_m['false_alarm_episodes']:>6} {off:>10}"
        )

    print("\n--- 95% BLOCK-BOOTSTRAP CONFIDENCE INTERVALS ---")
    for name in MODEL_ORDER:
        if name == "naive_all_negative":
            continue
        ci = results_out[name]["bootstrap_95ci"]
        pa_str = (
            f"{ci['pr_auc']['point']:.3f} [{ci['pr_auc']['ci_low']:.3f}, {ci['pr_auc']['ci_high']:.3f}]"
            if ci["pr_auc"]["point"] is not None else "N/A"
        )
        print(
            f"  {name:<20} | "
            f"F1={ci['f1']['point']:.3f} [{ci['f1']['ci_low']:.3f},{ci['f1']['ci_high']:.3f}] | "
            f"PR-AUC={pa_str} | "
            f"EvF1={ci['event_f1']['point']:.3f} [{ci['event_f1']['ci_low']:.3f},{ci['event_f1']['ci_high']:.3f}] | "
            f"OnsetR={ci['onset_hit_rate']['point']:.3f} [{ci['onset_hit_rate']['ci_low']:.3f},{ci['onset_hit_rate']['ci_high']:.3f}]"
        )

    # 6. Save JSON report
    payload = {
        "experiment": "Step 3 Fix — Persistence Baseline, Event-Level Evaluation & Block-Bootstrap CIs",
        "dataset": str(PRIMARY_DATASET.relative_to(ROOT)),
        "horizon_h": HORIZON_H,
        "test_split": {
            "start": str(test_ts.min()),
            "end": str(test_ts.max()),
            "n_rows": int(len(test_df)),
            "n_positive_hours": int(y_true_split.sum()),
            "n_true_storm_events": results_out["random_forest"]["event_level_strict"]["n_events"],
            "n_bootstrap_blocks": n_blocks,
        },
        "definitions": {
            "positive_hit_meaning": (
                "A positive hit (true positive) means the model correctly predicted thunderstorm "
                "occurrence in the next hour (t+1h), where labels are derived from METAR present_weather "
                "TS* codes and are not yet independently validated against IMD or lightning network data."
            ),
            "persistence_rule": (
                "Predict thunder at t+1h if thunder was observed at the prior hour t "
                "(y_pred[t] = 1 iff thunder_flag[t] == 1). Deterministic binary rule; PR-AUC is N/A."
            ),
            "event_level_strict": (
                "True storm spells group consecutive y_true==1 target hours separated by <= 3 quiet hours "
                "(matching analysis.thunder_onsets). Alarm episodes group y_pred==1 target hours with <= 3h gap. "
                "An event is detected if any y_pred==1 falls inside [event_start, event_end]. "
                "Onset hit checks specifically whether y_pred==1 at event_start (predicted at event_start - 1h). "
                "False-alarm episodes are predicted alarm episodes that do not overlap any true storm spell."
            ),
            "event_level_lead2h": (
                "Same spell clustering, but extends the detection window to 2 hours before onset "
                "([event_start - 2h, event_end]) to credit slightly early warnings."
            ),
            "bootstrap_ci": (
                f"Event-preserving calendar-day block bootstrap ({N_BOOTSTRAP} replicates, "
                f"95% percentile CI, seed={RANDOM_SEED}). Resamples {n_blocks} blocks with replacement "
                "(calendar dates connected by midnight-crossing storm spells are merged into one block)."
            ),
        },
        "results": results_out,
    }

    out_json = REPORTS / "step3_persistence_ci_events.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[5] Saved -> {out_json.relative_to(ROOT)}")

    # 7. Update model_comparison_metrics.json cleanly (add persistence entry, preserve ML values)
    comp_path = REPORTS / "model_comparison_metrics.json"
    if comp_path.exists():
        with open(comp_path, "r", encoding="utf-8") as f:
            comp = json.load(f)

        pers_entry = dict(results_out["persistence"]["hour_level"])
        pers_entry["val_threshold_used"] = None
        pers_entry["val_precision"] = None
        pers_entry["val_recall"] = None
        pers_entry["val_f1"] = None
        pers_entry["rule_note"] = "Deterministic 1-h persistence: y_pred[t] = thunder[t]; PR-AUC is N/A."

        # Rebuild results dict keeping persistence visible right alongside ML models
        old_results = comp.get("results", {})
        new_results = {"persistence": pers_entry}
        for k, v in old_results.items():
            if k != "persistence":
                new_results[k] = v
        comp["results"] = new_results
        comp["persistence_and_ci_report"] = str(out_json.relative_to(ROOT))
        comp["positive_hit_note"] = payload["definitions"]["positive_hit_meaning"]

        with open(comp_path, "w", encoding="utf-8") as f:
            json.dump(comp, f, indent=2)
        print(f"[6] Updated -> {comp_path.relative_to(ROOT)} (added persistence baseline)")


if __name__ == "__main__":
    main()
