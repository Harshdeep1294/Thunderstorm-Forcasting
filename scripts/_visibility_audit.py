"""
Read-only audit: why does the test set effectively stop at 2026-05-27?

Checks:
  1. Monthly non-null counts for all key meteorological columns,
     2024-01 through 2026-10, in the PROCESSED dataset (before feature engineering).
  2. Monthly non-null counts in the HOURLY GRID after feature engineering
     but BEFORE dropna() — so we can see which columns are creating the gap.
  3. Monthly row counts surviving dropna() (the actual model input).
  4. Exact split boundaries and positive counts under calendar_year_split.
  5. Sample raw rows from April-October 2026 to check visibility encoding
     (9999, CAVOK, blank, etc.) in the RAW data.

Outputs: printed to stdout (captured into the audit report).
Does NOT modify any file.
"""
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thunderstorm.analysis import hourly_regular
from thunderstorm.config import PRIMARY_DATASET, REPORTS, DATA_RAW
from thunderstorm.data_loader import load_weather_csv
from thunderstorm.future.evaluation import calendar_year_split, split_summary
from thunderstorm.future.features import (
    add_cyclical_time_features,
    add_lag_and_trend_features,
)
from thunderstorm.future.targets import make_horizon_target

SEP = "=" * 70

CANDIDATE_FEATURE_COLS = [
    "temperature_c", "dew_point_c", "humidity_pct", "pressure_hpa",
    "wind_speed_kmh", "wind_direction_deg", "visibility_m",
]
LAG_HOURS  = (1, 3, 6)
GAP_HOURS  = 6
HORIZON_H  = 1
TARGET_COL = f"thunder_next_{HORIZON_H}h"

# ─────────────────────────────────────────────────────────────────
# 1. Load processed dataset
# ─────────────────────────────────────────────────────────────────
print(SEP)
print("SECTION 1 — PROCESSED DATASET MONTHLY NON-NULL COUNTS")
print(SEP)

df_raw, _ = load_weather_csv(str(PRIMARY_DATASET))
df_raw["_ym"] = df_raw["timestamp"].dt.to_period("M")
print(f"\nProcessed dataset: {len(df_raw):,} rows  "
      f"({df_raw['timestamp'].min()} → {df_raw['timestamp'].max()})\n")

# Key columns to audit
audit_cols = CANDIDATE_FEATURE_COLS + ["thunder", "present_weather"]
audit_cols = [c for c in audit_cols if c in df_raw.columns]

# Monthly non-null counts for 2024-01 → 2026-10
mask = (df_raw["_ym"] >= "2024-01") & (df_raw["_ym"] <= "2026-10")
df_audit = df_raw[mask].copy()

monthly_nn = df_audit.groupby("_ym")[audit_cols].count()
# Also add total rows per month
monthly_nn.insert(0, "total_rows", df_audit.groupby("_ym").size())
print("Monthly non-null counts (processed CSV, 2024-01 → 2026-10):")
print(monthly_nn.to_string())

# ─────────────────────────────────────────────────────────────────
# 2. Build hourly grid + feature engineering, audit BEFORE dropna
# ─────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("SECTION 2 — HOURLY GRID + FEATURES, BEFORE dropna()")
print(SEP)

feat_cols_present = [c for c in CANDIDATE_FEATURE_COLS if c in df_raw.columns]
h = hourly_regular(df_raw, feat_cols_present)

# Build target
thunder_flag = h["thunder"]
y_all = make_horizon_target(thunder_flag, HORIZON_H)

# Feature engineering
h_df = h[feat_cols_present].reset_index()
h_df.columns = ["timestamp"] + feat_cols_present
h_df = add_lag_and_trend_features(h_df, feat_cols_present, lags=LAG_HOURS)
h_df = add_cyclical_time_features(h_df, ts_col="timestamp")
h_df = h_df.set_index("timestamp")
h_df[TARGET_COL] = y_all

# Restrict to 2024-01 → 2026-10 for audit
mask2 = (h_df.index >= "2024-01-01") & (h_df.index <= "2026-10-31 23:59")
h_audit = h_df[mask2].copy()
h_audit["_ym"] = h_audit.index.to_period("M")

print(f"\nHourly grid rows in 2024-01 → 2026-10: {len(h_audit):,}")
print(f"  of which target is non-null: {h_audit[TARGET_COL].notna().sum():,}")
print(f"  of which target == 1 (storm): {(h_audit[TARGET_COL]==1).sum():,}")

# Monthly counts by column — focusing on visibility lag/change cols
vis_cols = [c for c in h_audit.columns if "visibility" in c]
key_cols_fe = ["visibility_m", "temperature_c", "dew_point_c",
               "pressure_hpa", "humidity_pct"] + vis_cols[:6]
key_cols_fe = [c for c in key_cols_fe if c in h_audit.columns]

monthly_fe = h_audit.groupby("_ym")[key_cols_fe].count()
monthly_fe.insert(0, "total_rows", h_audit.groupby("_ym").size())
monthly_fe["any_null_row"] = (
    h_audit[key_cols_fe].isnull().any(axis=1)
    .groupby(h_audit["_ym"]).sum().astype(int)
)
print("\nMonthly non-null counts after feature engineering (before dropna):")
print(monthly_fe.to_string())

# ─────────────────────────────────────────────────────────────────
# 3. After dropna() — surviving rows per month
# ─────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("SECTION 3 — ROWS SURVIVING dropna() BY MONTH (2024-01 → 2026-10)")
print(SEP)

feature_cols = [c for c in h_df.columns if c != TARGET_COL]
h_clean = h_df.dropna()
h_clean_audit = h_clean[(h_clean.index >= "2024-01-01") &
                         (h_clean.index <= "2026-10-31 23:59")].copy()
h_clean_audit["_ym"] = h_clean_audit.index.to_period("M")

surviving = h_clean_audit.groupby("_ym").agg(
    rows=("_ym", "size"),
    storm_positives=(TARGET_COL, lambda x: (x == 1).sum())
).reset_index()

print("\nRows surviving dropna() and storm positives, by month:")
print(surviving.to_string(index=False))
print(f"\nFull h_df (all years) rows before dropna: {len(h_df):,}")
print(f"Full h_df rows after dropna:  {len(h_clean):,}")
print(f"Last row in clean data: {h_clean.index.max()}")
print(f"First 2026 row in clean data: ", end="")
clean_2026 = h_clean[h_clean.index >= "2026-01-01"]
print(clean_2026.index.min() if len(clean_2026) > 0 else "NONE")
print(f"Last 2026 row in clean data:  ", end="")
print(clean_2026.index.max() if len(clean_2026) > 0 else "NONE")

# ─────────────────────────────────────────────────────────────────
# 4. Which COLUMN causes row removal in 2026?
# ─────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("SECTION 4 — WHICH COLUMN CAUSES ROW REMOVAL IN 2026?")
print(SEP)

h_2026 = h_df[h_df.index >= "2026-01-01"].copy()
print(f"\n2026 rows in full feature matrix (before dropna): {len(h_2026):,}")

# Count null values per column in 2026
null_2026 = h_2026.isnull().sum().sort_values(ascending=False)
null_2026 = null_2026[null_2026 > 0]
print("\nColumns with nulls in 2026 rows (sorted by count):")
for col, cnt in null_2026.items():
    pct = cnt / len(h_2026) * 100
    print(f"  {col:<45} {cnt:>6} null  ({pct:5.1f}%)")

# Which rows in 2026 survive?
h_2026_clean = h_2026.dropna()
print(f"\n2026 rows AFTER dropna: {len(h_2026_clean):,}")
if len(h_2026_clean) > 0:
    print(f"  First: {h_2026_clean.index.min()}")
    print(f"  Last:  {h_2026_clean.index.max()}")

# Monthly survival in 2026
h_2026["_ym"] = h_2026.index.to_period("M")
monthly_2026 = pd.DataFrame({
    "total_rows":    h_2026.groupby("_ym").size(),
    "null_rows":     h_2026.isnull().any(axis=1).groupby(h_2026["_ym"]).sum(),
    "surviving":     h_2026_clean.assign(_ym=h_2026_clean.index.to_period("M")).groupby("_ym").size()
                     if len(h_2026_clean) else pd.Series(dtype=int),
})
monthly_2026["pct_surviving"] = (monthly_2026["surviving"] / monthly_2026["total_rows"] * 100).round(1)
print("\nMonthly 2026 row survival breakdown:")
print(monthly_2026.fillna(0).to_string())

# ─────────────────────────────────────────────────────────────────
# 5. Visibility_m in RAW data for 2026 — sample values
# ─────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("SECTION 5 — visibility_m IN PROCESSED DATA (2026): VALUE DISTRIBUTION")
print(SEP)

df_2026_raw = df_raw[df_raw["timestamp"] >= "2026-01-01"].copy()
print(f"\nProcessed rows from 2026: {len(df_2026_raw):,}")
print(f"  visibility_m non-null: {df_2026_raw['visibility_m'].notna().sum():,}")
print(f"  visibility_m null:     {df_2026_raw['visibility_m'].isna().sum():,}")

# Monthly null counts in 2026
df_2026_raw["_ym"] = df_2026_raw["timestamp"].dt.to_period("M")
vis_monthly = df_2026_raw.groupby("_ym")["visibility_m"].agg(
    total="count",
    non_null=lambda x: x.notna().sum(),
    null=lambda x: x.isna().sum(),
    pct_null=lambda x: round(x.isna().mean() * 100, 1),
)
print("\nMonthly visibility_m null counts in 2026 (processed data):")
print(vis_monthly.to_string())

# Value distribution for non-null
if df_2026_raw["visibility_m"].notna().any():
    print("\nValue counts for visibility_m in 2026 (top 20 values):")
    print(df_2026_raw["visibility_m"].value_counts().head(20))

# Check raw CSV for 2026 — look for CAVOK / 9999 tokens
print(f"\n{SEP}")
print("SECTION 5b — RAW CSV SAMPLE ROWS FOR 2026 (looking for CAVOK/9999/encoding)")
print(SEP)

raw_csvs = sorted(DATA_RAW.glob("*.csv"))
print(f"Raw CSV files found: {[p.name for p in raw_csvs]}")
for rp in raw_csvs[:2]:
    try:
        raw_df = pd.read_csv(rp, nrows=0)
        print(f"\n{rp.name} columns: {list(raw_df.columns)}")
        # Read a small sample from 2026
        raw_full = pd.read_csv(rp, low_memory=False)
        # Find timestamp column
        ts_col = None
        for c in raw_full.columns:
            if "date" in c.lower() or "time" in c.lower():
                ts_col = c
                break
        if ts_col:
            raw_full[ts_col] = pd.to_datetime(raw_full[ts_col], errors="coerce")
            raw_2026 = raw_full[raw_full[ts_col] >= "2026-01-01"].head(5)
            print(f"Sample 2026 rows ({len(raw_full[raw_full[ts_col] >= '2026-01-01']):,} total in 2026):")
            # Look for visibility-like columns
            vis_raw_cols = [c for c in raw_full.columns if "vis" in c.lower() or "VIS" in c]
            print(f"Visibility-related columns: {vis_raw_cols}")
            if vis_raw_cols:
                print(raw_2026[[ts_col] + vis_raw_cols].to_string())
            # Also check for CAVOK
            for c in raw_full.columns:
                if raw_full[c].dtype == object:
                    hits = raw_full[raw_full[ts_col] >= "2026-01-01"][c].astype(str).str.contains("CAVOK|9999", na=False)
                    if hits.any():
                        print(f"\n  Column '{c}' has CAVOK/9999 in 2026: {hits.sum()} rows")
                        print(raw_2026[[ts_col, c]].to_string())
                        break
    except Exception as e:
        print(f"  Could not read {rp.name}: {e}")

# ─────────────────────────────────────────────────────────────────
# 6. Exact split boundaries and positive counts
# ─────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("SECTION 6 — EXACT SPLIT BOUNDARIES AND POSITIVE COUNTS")
print(SEP)

h_reset = h_clean.reset_index()
h_reset.columns = ["timestamp"] + list(h_reset.columns[1:])
train_df, val_df, test_df = calendar_year_split(
    h_reset, ts_col="timestamp", gap_hours=GAP_HOURS
)
ss = split_summary(train_df, val_df, test_df,
                   ts_col="timestamp", target_col=TARGET_COL)

print(f"\nTrain:  {ss['train_start']}  →  {ss['train_end']}")
print(f"        {ss['train_rows']:,} rows, {ss['train_positives']} positives")
print(f"\nVal:    {ss['val_start']}  →  {ss['val_end']}")
print(f"        {ss['val_rows']:,} rows, {ss['val_positives']} positives")
print(f"\nTest:   {ss['test_start']}  →  {ss['test_end']}")
print(f"        {ss['test_rows']:,} rows, {ss['test_positives']} positives")

print(f"\nTest set positives by month:")
test_df["_ym"] = test_df["timestamp"].dt.to_period("M")
test_pos = test_df.groupby("_ym")[TARGET_COL].agg(
    rows="count",
    positives=lambda x: (x == 1).sum()
)
print(test_pos.to_string())

print(f"\nTest set positives by year:")
test_df["_yr"] = test_df["timestamp"].dt.year
test_yr = test_df.groupby("_yr")[TARGET_COL].agg(
    rows="count",
    positives=lambda x: (x == 1).sum()
)
print(test_yr.to_string())

print(f"\n{SEP}")
print("AUDIT COMPLETE — no files modified")
print(SEP)
