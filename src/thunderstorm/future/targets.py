"""Thunderstorm forecast-target construction.

IMPORTANT SAFETY RULES — read before using
-------------------------------------------
1. The ``event`` column MUST come from an observed weather-code flag, e.g.
   ``thunder_candidate_flag`` from analysis.py.  Rain codes are NEVER a
   valid proxy for thunderstorms.
2. Hours with no observation row on the regular grid carry NaN in the event
   column.  Those NaN values propagate into the target so that unobserved
   hours are NEVER assumed to be non-thunderstorm (class 0).
3. This module only builds the *forecast* target (looking forward in time).
   The event column itself must NOT appear as a model feature.
"""
from __future__ import annotations

import pandas as pd

HORIZONS_HOURS = (1, 3, 6)

# ---------------------------------------------------------------------------
# Rain-safety guard
# ---------------------------------------------------------------------------
_RAIN_COLUMN_NAMES = {
    "rain", "rainfall", "precipitation", "precipitation_mm",
    "rain_mm", "precip", "precip_mm",
}


def assert_no_rain_as_target(event_series_name: str) -> None:
    """Raise ValueError when the event column looks like a rain column.

    This is a lightweight name-based check.  It catches the common mistake
    of passing precipitation data as the thunderstorm event series.
    """
    if str(event_series_name).lower().strip() in _RAIN_COLUMN_NAMES:
        raise ValueError(
            f"Column '{event_series_name}' looks like precipitation data. "
            "Rain is NOT a valid thunderstorm event signal. "
            "Use the thunder_candidate_flag from analysis.py instead."
        )


# ---------------------------------------------------------------------------
# Core target builder
# ---------------------------------------------------------------------------

def make_horizon_target(event: pd.Series, horizon_h: int) -> pd.Series:
    """Return a forecast target for each row ``t`` in ``event``.

    ``target[t] = 1``   — a thunderstorm is confirmed in hours t+1 … t+h.
    ``target[t] = 0``   — no thunderstorm AND every hour in the window is observed.
    ``target[t] = NaN`` — at least one hour in the window is unobserved
                          (we cannot know whether a storm occurred); OR the
                          window runs past the end of the data.

    Parameters
    ----------
    event : pd.Series
        1.0 / 0.0 / NaN on a **regular** hourly DatetimeIndex.
        * 1.0  = thunderstorm reported this hour.
        * 0.0  = observation exists, no thunderstorm.
        * NaN  = no observation (unobserved hour).  NEVER assumed to be 0.
    horizon_h : int
        Forecast horizon in hours (1, 3, or 6 are the standard choices).

    Safety checks
    -------------
    * Raises ``ValueError`` if ``event`` does not have a DatetimeIndex.
    * Raises ``ValueError`` if ``event.name`` looks like a rain column.
    * ``asfreq("h")`` is applied so duplicate or off-hour entries are
      handled consistently (they are silently dropped; use
      ``analysis.hourly_regular`` to build a clean grid first).
    """
    if not isinstance(event.index, pd.DatetimeIndex):
        raise ValueError(
            "event must have a DatetimeIndex. "
            "Build the hourly grid with analysis.hourly_regular() first."
        )

    # Rain-safety guard: catch the accidental use of precipitation as target.
    if event.name is not None:
        assert_no_rain_as_target(event.name)

    event = event.astype(float).asfreq("h")

    # Stack the future hours side by side: columns k=1 … horizon_h
    future = pd.concat(
        [event.shift(-k) for k in range(1, horizon_h + 1)], axis=1
    )

    any_event   = future.max(axis=1, skipna=True) == 1  # True when storm confirmed
    any_unknown = future.isna().any(axis=1)             # True when any hour unobserved

    target = pd.Series(0.0, index=event.index)
    target[any_unknown] = float("nan")   # unknown takes priority over 0
    target[any_event]   = 1.0           # confirmed event takes priority over NaN

    return target.rename(f"thunder_next_{horizon_h}h")


def build_all_targets(event: pd.Series) -> pd.DataFrame:
    """Build 1 h, 3 h and 6 h forecast targets in one call."""
    return pd.concat(
        [make_horizon_target(event, h) for h in HORIZONS_HOURS], axis=1
    )


# ---------------------------------------------------------------------------
# Diagnostic helpers
# ---------------------------------------------------------------------------

def target_summary(target: pd.Series) -> dict:
    """Return a plain-English summary dict for a single horizon target.

    Use this to verify counts before training, e.g.::

        from thunderstorm.future.targets import target_summary
        print(target_summary(make_horizon_target(thunder_flag, 1)))
    """
    n_total    = len(target)
    n_positive = int((target == 1).sum())
    n_negative = int((target == 0).sum())
    n_unknown  = int(target.isna().sum())
    n_labelled = n_positive + n_negative
    imbalance  = (n_negative / n_positive) if n_positive > 0 else float("inf")

    return {
        "horizon":          target.name,
        "total_rows":       n_total,
        "labelled_rows":    n_labelled,   # rows usable for training/evaluation
        "positive_rows":    n_positive,   # thunderstorm hours
        "negative_rows":    n_negative,   # confirmed non-thunderstorm hours
        "unknown_rows":     n_unknown,    # excluded — never assumed negative
        "imbalance_neg_pos": round(imbalance, 1),
        "positive_rate_pct": round(n_positive / n_labelled * 100, 2) if n_labelled else None,
    }

