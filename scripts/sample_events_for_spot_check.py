"""
Select a deterministic sample of held-out test timestamps for manual METAR vs.
IMD / lightning label validation.

IMPORTANT:
  * This script NEVER invents or fetches fake IMD or lightning records.
  * It extracts real observed columns from the processed GHCNh dataset and
    real model predictions from reports/model_comparison_predictions/, and leaves
    the external verification columns BLANK for manual entry.

Output:
  reports/label_validation_spot_check_sample.csv

Run from project root:
    .venv\\Scripts\\python.exe scripts/sample_events_for_spot_check.py
"""
from __future__ import annotations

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

from thunderstorm.analysis import rain_code_flag                              # noqa: E402
from thunderstorm.config import PRIMARY_DATASET, REPORTS                      # noqa: E402
from thunderstorm.data_loader import load_weather_csv                         # noqa: E402

PRED_DIR = REPORTS / "model_comparison_predictions"
OUT_PATH = REPORTS / "label_validation_spot_check_sample.csv"

RANDOM_SEED = 42
PER_CATEGORY_MAX = 10   # up to 40 total rows across 4 verification categories


def build_spot_check_sample(
    df_raw: pd.DataFrame,
    rf_preds: pd.DataFrame,
    pers_preds: pd.DataFrame | None = None,
    *,
    per_category: int = PER_CATEGORY_MAX,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Build a deterministic stratified spot-check DataFrame for manual review."""
    rng = np.random.default_rng(random_state)

    raw = df_raw.copy()
    raw["timestamp"] = pd.to_datetime(raw["timestamp"]).dt.floor("h")
    raw["_rain_flag"] = rain_code_flag(raw)

    # Collapse any duplicate sub-hourly rows to hourly view for clean lookup
    agg_raw = (
        raw.groupby("timestamp", as_index=True)
        .agg(
            present_weather=("present_weather", lambda s: " | ".join(
                str(v) for v in s.dropna().astype(str).unique() if str(v).strip()
            )),
            rain_reported=("_rain_flag", "max"),
            temperature_c=("temperature_c", "mean"),
            dew_point_c=("dew_point_c", "mean"),
            humidity_pct=("humidity_pct", "mean"),
            pressure_hpa=("pressure_hpa", "mean"),
            wind_speed_kmh=("wind_speed_kmh", "mean"),
        )
    )

    df = rf_preds.copy()
    df["origin_timestamp_ist"] = pd.to_datetime(df["timestamp"])
    df["target_timestamp_ist"] = df["origin_timestamp_ist"] + pd.Timedelta(hours=1)
    df = df.rename(columns={"y_true": "y_true_metar_ts", "y_pred": "rf_y_pred", "y_prob": "rf_y_prob"})

    if pers_preds is not None and len(pers_preds) == len(df):
        df["persistence_y_pred"] = pers_preds["y_pred"].to_numpy(dtype=int)
    else:
        df["persistence_y_pred"] = pd.NA

    # Attach origin-hour weather context and target-hour METAR present_weather
    origin_lookup = agg_raw.reindex(df["origin_timestamp_ist"]).reset_index(drop=True)
    target_lookup = agg_raw.reindex(df["target_timestamp_ist"]).reset_index(drop=True)

    df["origin_present_weather"] = origin_lookup["present_weather"].fillna("")
    df["target_present_weather"] = target_lookup["present_weather"].fillna("")
    df["target_rain_reported"] = target_lookup["rain_reported"].fillna(False).astype(bool)
    df["origin_temp_c"] = origin_lookup["temperature_c"].round(2)
    df["origin_pressure_hpa"] = origin_lookup["pressure_hpa"].round(2)
    df["origin_wind_speed_kmh"] = origin_lookup["wind_speed_kmh"].round(2)

    # Four disjoint categories from real test rows
    cat_specs = [
        ("confirmed_ts_rf_hit", (df["y_true_metar_ts"] == 1) & (df["rf_y_pred"] == 1)),
        ("confirmed_ts_rf_miss", (df["y_true_metar_ts"] == 1) & (df["rf_y_pred"] == 0)),
        ("false_alarm_no_ts", (df["y_true_metar_ts"] == 0) & (df["rf_y_pred"] == 1)),
        (
            "rain_without_ts_negative",
            (df["y_true_metar_ts"] == 0) & (df["rf_y_pred"] == 0) & df["target_rain_reported"],
        ),
    ]

    picked_frames: list[pd.DataFrame] = []
    for cat_name, mask in cat_specs:
        pool = df[mask].sort_values("origin_timestamp_ist").copy()
        if len(pool) == 0:
            continue
        take = min(per_category, len(pool))
        chosen_idx = np.sort(rng.choice(len(pool), size=take, replace=False))
        sub = pool.iloc[chosen_idx].copy()
        sub.insert(0, "spot_check_category", cat_name)
        picked_frames.append(sub)

    if not picked_frames:
        return pd.DataFrame()

    out = pd.concat(picked_frames, ignore_index=True)

    # Order columns clearly and append BLANK columns for manual IMD / lightning entry
    ordered_cols = [
        "spot_check_category",
        "origin_timestamp_ist",
        "target_timestamp_ist",
        "y_true_metar_ts",
        "target_present_weather",
        "origin_present_weather",
        "rf_y_pred",
        "rf_y_prob",
        "persistence_y_pred",
        "origin_temp_c",
        "origin_pressure_hpa",
        "origin_wind_speed_kmh",
    ]
    out = out[ordered_cols].copy()
    out["imd_bulletin_match"] = ""
    out["lightning_network_match"] = ""
    out["reviewer_verdict"] = ""
    out["notes"] = ""
    return out


def main() -> None:
    if not PRIMARY_DATASET.exists():
        sys.exit(f"BLOCKER: primary dataset not found at {PRIMARY_DATASET}")
    rf_path = PRED_DIR / "random_forest_predictions.csv"
    if not rf_path.exists():
        sys.exit(f"BLOCKER: RF predictions not found at {rf_path}")

    df_raw, _ = load_weather_csv(str(PRIMARY_DATASET))
    rf_preds = pd.read_csv(rf_path)
    pers_path = PRED_DIR / "persistence_predictions.csv"
    pers_preds = pd.read_csv(pers_path) if pers_path.exists() else None

    sample = build_spot_check_sample(df_raw, rf_preds, pers_preds)
    REPORTS.mkdir(parents=True, exist_ok=True)
    sample.to_csv(OUT_PATH, index=False)

    print(f"Saved {len(sample)} spot-check rows -> {OUT_PATH.relative_to(ROOT)}")
    print(sample["spot_check_category"].value_counts().to_string())


if __name__ == "__main__":
    main()
