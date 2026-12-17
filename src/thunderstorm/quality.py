"""Data-quality checks: overview, missing values, duplicates, intervals, ranges."""
from __future__ import annotations

import pandas as pd

from .config import NUMERIC_COLS, TIMESTAMP, VALID_RANGES


def overview(df: pd.DataFrame) -> dict:
    start, end = df[TIMESTAMP].min(), df[TIMESTAMP].max()
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "start": start,
        "end": end,
        "span_days": round((end - start).total_seconds() / 86400, 1),
        "years_covered": sorted(df[TIMESTAMP].dt.year.unique().tolist()),
    }


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in df.columns if c != TIMESTAMP and c != "data_source"]
    out = pd.DataFrame({
        "missing_count": df[cols].isna().sum(),
        "missing_pct": (df[cols].isna().mean() * 100).round(2),
        "non_missing": df[cols].notna().sum(),
    })
    return out.sort_values("missing_pct", ascending=False)


def monthly_missing_pct(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    """Rows = year-month, columns = variable, values = % missing (for the heatmap)."""
    cols = cols or [c for c in NUMERIC_COLS if c in df.columns]
    key = df[TIMESTAMP].dt.to_period("M").astype(str)
    return (df[cols].isna().groupby(key).mean() * 100).round(1)


def duplicate_report(df: pd.DataFrame) -> dict:
    return {
        "duplicate_timestamps": int(df[TIMESTAMP].duplicated().sum()),
        "fully_duplicated_rows": int(df.duplicated().sum()),
    }


def interval_report(df: pd.DataFrame) -> dict:
    """Timestamp spacing: what is the usual step, and where are the gaps?"""
    ts = df[TIMESTAMP].drop_duplicates().sort_values()
    diffs = ts.diff().dropna()
    if diffs.empty:
        return {"expected_step": None, "step_counts": {}, "gaps": pd.DataFrame(),
                "missing_steps_total": 0, "pct_on_expected_step": None}
    step = diffs.mode().iloc[0]
    counts = diffs.value_counts().head(8)
    gap_mask = diffs > step
    gaps = pd.DataFrame({
        "gap_starts_after": ts.shift(1)[diffs.index][gap_mask],
        "gap_ends_at": ts[diffs.index][gap_mask],
        "gap_length": diffs[gap_mask],
    })
    gaps["missing_steps"] = (gaps["gap_length"] / step).round().astype(int) - 1
    gaps = gaps.sort_values("gap_length", ascending=False).reset_index(drop=True)
    return {
        "expected_step": step,
        "step_counts": {str(k): int(v) for k, v in counts.items()},
        "gaps": gaps,
        "missing_steps_total": int(gaps["missing_steps"].sum()) if len(gaps) else 0,
        "pct_on_expected_step": round(float((diffs == step).mean() * 100), 2),
    }


def range_check(df: pd.DataFrame) -> pd.DataFrame:
    """Count values outside plausible limits. Values are flagged, NOT changed."""
    rows = []
    for col, (lo, hi) in VALID_RANGES.items():
        if col in df.columns:
            s = df[col].dropna()
            rows.append({"variable": col, "plausible_min": lo, "plausible_max": hi,
                         "observed_min": s.min() if len(s) else None,
                         "observed_max": s.max() if len(s) else None,
                         "outside_range": int(((s < lo) | (s > hi)).sum())})
    return pd.DataFrame(rows)


def summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in NUMERIC_COLS if c in df.columns]
    return df[cols].describe().T.round(2)


def coverage_by_year(df: pd.DataFrame) -> pd.DataFrame:
    """Hours with data per year vs hours that year could have had."""
    t = df[TIMESTAMP]
    hours = df.assign(_h=t.dt.floor("h")).drop_duplicates("_h")
    g = hours.groupby(hours["_h"].dt.year).size().rename("hours_with_data").to_frame()
    g.index.name = "year"
    yrs = g.index.to_series()
    full = pd.Series({y: (366 if pd.Timestamp(y, 1, 1).is_leap_year else 365) * 24 for y in g.index})
    last = t.max()
    if last.year in full.index:  # current (partial) year only counts up to its last record
        full[last.year] = int((last - pd.Timestamp(last.year, 1, 1)).total_seconds() // 3600) + 1
    g["possible_hours"] = full
    g["coverage_pct"] = (g["hours_with_data"] / g["possible_hours"] * 100).round(1)
    g["raw_rows"] = df.groupby(t.dt.year).size()
    return g
