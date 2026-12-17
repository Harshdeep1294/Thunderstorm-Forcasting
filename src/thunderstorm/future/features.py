"""Feature engineering for thunderstorm forecasting.

DESIGN PRINCIPLES
-----------------
* All features at row ``t`` use ONLY information available at or before hour
  ``t``.  No future observations are used.  This is the strongest leakage
  prevention rule.
* Lag / change features are built with ``DataFrame.shift(k)``, which is
  only time-correct when the DataFrame has a **regular, gap-free hourly
  index** (one row per hour, missing hours represented as NaN rows — not
  missing rows).  Call ``assert_regular_hourly_index`` before calling any
  lag function.
* The ``present_weather`` column (the raw thunderstorm-label source) must
  NEVER appear as a model feature.  ``assert_no_target_leakage`` catches
  this by name.
* Rain columns (precipitation_mm etc.) can legitimately be features IF
  they are past-only.  However, because precipitation is 99 % missing in
  this dataset it is excluded from the default feature set.
* Exploratory statistics (pre-storm profiles, climatology) computed on the
  full dataset — including test years — are useful for understanding data
  but should NOT drive feature-selection decisions once the train/test
  split is fixed.  Any feature added after looking at test-period patterns
  introduces a form of analyst leakage.  Document every feature choice and
  the data it was based on.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

TARGET_COLUMN_PREFIXES = ("thunder_next_", "target_")   # target columns banned from features
TARGET_COLUMN_PREFIX = "thunder_next_"   # backwards-compatible constant

# Column names that are raw label sources — they must never be raw features.
_LABEL_SOURCE_COLUMNS = {
    "thunder",           # raw hourly_regular() output: must go via issue-time builder
    "present_weather",   # raw METAR string — may encode non-past / target metadata
}

# Explicit issue-time thunder-state features permitted in Model v2:
# At forecast origin hour t (predicting t + 1 h), METAR observations up to and
# including hour t are already available.  Using thunder_now (at t),
# thunder_lag1h (at t-1h), thunder_lag3h (at t-3h), and hours_since_last_thunder
# (computed strictly from <= t) aligns ML models with the 1-h persistence
# baseline without peeking at t+1h or any future row.
ISSUE_TIME_THUNDER_FEATURES = (
    "thunder_now",
    "thunder_lag1h",
    "thunder_lag3h",
    "hours_since_last_thunder",
)


# ---------------------------------------------------------------------------
# Lag and change features
# ---------------------------------------------------------------------------

def add_lag_and_trend_features(
    df: pd.DataFrame,
    cols: list[str],
    lags: tuple[int, ...] = (1, 3, 6),
) -> pd.DataFrame:
    """Add past values and past changes for each column in ``cols``.

    For every column ``c`` and lag ``k`` (in hours), two columns are added:

    * ``c_lag{k}h``  — the value of ``c`` exactly ``k`` hours ago.
    * ``c_chg{k}h``  — the change in ``c`` over the last ``k`` hours
                        (current minus ``k``-hour-ago value).

    The lag is computed with ``shift(k)`` on the DataFrame **rows**.  This
    is only time-correct when the DataFrame has a regular hourly grid with
    one row per hour and no missing rows (use NaN rows for unobserved
    hours).  Call ``assert_regular_hourly_index`` before calling this
    function.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``timestamp`` column or have a DatetimeIndex at
        1-hour spacing.
    cols : list of str
        Base meteorological columns to lag (e.g. ``["temperature_c",
        "pressure_hpa"]``).
    lags : tuple of int
        Lag values in hours.  Default: (1, 3, 6).

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` with extra lag / change columns appended.
    """
    out = df.copy()
    for c in cols:
        if c not in out.columns:
            continue
        for k in lags:
            out[f"{c}_lag{k}h"] = out[c].shift(k)
            out[f"{c}_chg{k}h"] = out[c] - out[c].shift(k)
    return out


# ---------------------------------------------------------------------------
# Issue-time thunder-state features (strictly <= t, no future leakage)
# ---------------------------------------------------------------------------

def add_issue_time_thunder_features(
    df: pd.DataFrame,
    thunder_flag: pd.Series,
    *,
    ts_col: str | None = "timestamp",
    cap_hours: int = 168,
) -> pd.DataFrame:
    """Add 4 issue-time thunder-state features strictly known at origin hour ``t``.

    At forecast issue time ``t`` (to predict ``t + 1 h``), the station's own
    observation at hour ``t`` and earlier is already available.  The 4 added
    features are:

    * ``thunder_now``               — thunder flag at hour ``t`` (1 / 0 / NaN).
    * ``thunder_lag1h``             — thunder flag at ``t - 1 h``.
    * ``thunder_lag3h``             — thunder flag at ``t - 3 h``.
    * ``hours_since_last_thunder``  — integer hours elapsed since the most recent
                                      observed thunder at or before hour ``t``
                                      (0.0 when ``thunder_now == 1``, capped at
                                      ``cap_hours`` = 168 h by default).

    Leakage & missingness rules
    ---------------------------
    * Input ``df`` must already be on a regular 1-hour grid
      (``assert_regular_hourly_index``).
    * Unobserved hours (``NaN`` in ``thunder_flag``) stay ``NaN`` in
      ``thunder_now``, ``thunder_lag1h``, ``thunder_lag3h``, and
      ``hours_since_last_thunder`` — never silently coerced to 0.
    * Forward scan for ``hours_since_last_thunder`` inspects ONLY indices
      ``<= t``; altering any observation after ``t`` cannot change any feature
      at or before ``t``.
    """
    if not isinstance(thunder_flag.index, pd.DatetimeIndex):
        raise ValueError("thunder_flag must have a DatetimeIndex.")

    out = df.copy()
    if ts_col is not None and ts_col in out.columns:
        idx = pd.DatetimeIndex(out[ts_col])
    else:
        idx = pd.DatetimeIndex(out.index)

    aligned = thunder_flag.reindex(idx).astype(float)
    out["thunder_now"] = aligned.to_numpy()
    out["thunder_lag1h"] = aligned.shift(1).to_numpy()
    out["thunder_lag3h"] = aligned.shift(3).to_numpy()

    arr = aligned.to_numpy()
    since = np.full(len(arr), np.nan, dtype=float)
    last_thunder_pos = -1
    cap = float(cap_hours)
    for i, val in enumerate(arr):
        if np.isnan(val):
            # Preserve NaN at unobserved hours without overwriting storm history
            continue
        if val == 1.0:
            last_thunder_pos = i
            since[i] = 0.0
        else:
            since[i] = float(min(i - last_thunder_pos, cap)) if last_thunder_pos >= 0 else cap

    out["hours_since_last_thunder"] = since
    return out


# ---------------------------------------------------------------------------
# Cyclical time features
# ---------------------------------------------------------------------------

def add_cyclical_time_features(
    df: pd.DataFrame,
    ts_col: str = "timestamp",
) -> pd.DataFrame:
    """Encode hour-of-day and month-of-year as sine / cosine pairs.

    Cyclical encoding avoids the artificial jump from December → January
    or from 23:00 → 00:00 that a plain integer encoding would create.

    Columns added: ``hour_sin``, ``hour_cos``, ``month_sin``, ``month_cos``.

    These features depend ONLY on the timestamp value, not on any
    meteorological observation, so they are always available and free of
    leakage.
    """
    out = df.copy()
    ts = out[ts_col] if ts_col in out.columns else pd.Series(out.index, index=out.index)
    h = ts.dt.hour
    m = ts.dt.month
    out["hour_sin"]  = np.sin(2 * np.pi * h / 24)
    out["hour_cos"]  = np.cos(2 * np.pi * h / 24)
    out["month_sin"] = np.sin(2 * np.pi * m / 12)
    out["month_cos"] = np.cos(2 * np.pi * m / 12)
    return out


# ---------------------------------------------------------------------------
# Leakage guards
# ---------------------------------------------------------------------------

def assert_no_target_leakage(
    feature_columns: list[str],
    target_columns: tuple[str, ...] | list[str] = (),
    *,
    allow_issue_time_thunder: bool = True,
) -> None:
    """Raise ValueError if any forbidden column is in ``feature_columns``.

    Forbidden columns are:
    * Any column starting with ``thunder_next_`` or ``target_`` (future
      forecast targets).
    * Any column explicitly listed in ``target_columns``.
    * Any column in ``_LABEL_SOURCE_COLUMNS`` (``thunder``,
      ``present_weather``) — raw unvalidated label sources.

    Permitted issue-time thunder features (Model v2)
    ------------------------------------------------
    When ``allow_issue_time_thunder=True`` (default), the four explicit
    issue-time features in ``ISSUE_TIME_THUNDER_FEATURES`` (``thunder_now``,
    ``thunder_lag1h``, ``thunder_lag3h``, ``hours_since_last_thunder``) are
    deliberately allowed because they represent past/current observations at
    ``<= t`` when predicting ``t + 1 h`` (matching the operational availability
    of the 1-h persistence baseline).  Set ``allow_issue_time_thunder=False``
    for pure non-weather-code surface-sensor experiments (Option A v1).
    """
    explicit = set(target_columns)
    issue_time_set = set(ISSUE_TIME_THUNDER_FEATURES)
    bad = []
    for c in feature_columns:
        name = str(c)
        if not allow_issue_time_thunder and name in issue_time_set:
            bad.append(c)
            continue
        if (
            any(name.startswith(pref) for pref in TARGET_COLUMN_PREFIXES)
            or c in explicit
            or c in _LABEL_SOURCE_COLUMNS
        ):
            bad.append(c)

    if bad:
        raise ValueError(
            f"Forbidden column(s) found in the feature set (leakage risk): {bad}. "
            "Remove any 'thunder_next_*' or 'target_*' columns, raw 'thunder' flags, "
            "and 'present_weather' strings from the feature list."
        )


def assert_regular_hourly_index(
    df: pd.DataFrame,
    ts_col: str | None = None,
) -> None:
    """Raise ValueError unless timestamps are unique, sorted, on-the-hour,
    and exactly 1 hour apart everywhere.

    ``add_lag_and_trend_features`` uses ``shift(k)`` which is only
    time-correct on such a grid.  Call this guard before feature engineering
    to catch irregular frames early.

    Parameters
    ----------
    df : pd.DataFrame
        Frame with timestamps either as the index or in a column named by
        ``ts_col``.
    ts_col : str or None
        Name of the timestamp column.  If ``None``, the index is used.
    """
    ts = pd.DatetimeIndex(df.index if ts_col is None else df[ts_col])

    if ts.has_duplicates:
        raise ValueError(
            "Duplicate timestamps found. Collapse sub-hourly observations "
            "with analysis.hourly_regular() before building lag features."
        )
    if not ts.is_monotonic_increasing:
        raise ValueError(
            "Timestamps are not sorted in increasing order. "
            "Sort the DataFrame by timestamp first."
        )
    if (ts != ts.floor("h")).any():
        raise ValueError(
            "Some timestamps are not aligned to the hour (e.g. 01:30 instead "
            "of 01:00). Floor all timestamps first with analysis.hourly_regular()."
        )
    if len(ts) > 1 and not (
        ts.to_series().diff().dropna() == pd.Timedelta(hours=1)
    ).all():
        raise ValueError(
            "The timestamp series has gaps (some hours are completely missing). "
            "Reindex with asfreq('h') first so that missing hours become NaN rows "
            "rather than missing rows — lag features depend on this."
        )


# ---------------------------------------------------------------------------
# Analyst-leakage documentation helper
# ---------------------------------------------------------------------------

def describe_feature_provenance(feature_cols: list[str]) -> dict:
    """Return a plain-English breakdown of where each feature comes from.

    Use this to document which features were chosen and to check that none
    of them encode knowledge derived from the test period.

    Returns a dict with keys ``lag``, ``change``, ``cyclical``, ``base``,
    each holding a list of matching column names.
    """
    issue_time = [c for c in feature_cols if c in ISSUE_TIME_THUNDER_FEATURES]
    lag      = [c for c in feature_cols if "_lag"  in c and c not in issue_time]
    change   = [c for c in feature_cols if "_chg"  in c]
    cyclical = [c for c in feature_cols if c in {"hour_sin", "hour_cos", "month_sin", "month_cos"}]
    base     = [c for c in feature_cols if c not in lag + change + cyclical + issue_time]
    return {
        "base":       base,
        "lag":        lag,
        "change":     change,
        "cyclical":   cyclical,
        "issue_time": issue_time,
        "total":      len(feature_cols),
        "note": (
            "Lag and change features are computed from past observations only "
            "(no future leakage). Cyclical features use only the timestamp. "
            "Base features are current-hour observations — ensure they were not "
            "chosen by inspecting test-period statistics."
        ),
    }

