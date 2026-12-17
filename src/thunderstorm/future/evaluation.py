"""Time-based train/validation/test splitting and evaluation metrics.

SPLITTING PHILOSOPHY
--------------------
Thunderstorm forecasting is a time-series classification problem.  The
training data must ALWAYS precede the validation and test data in calendar
time.  Random or stratified splitting would let the model see future
observations during training, inflating reported performance.

Two split strategies are provided:

1. ``chronological_split`` — fraction-based, keeps the existing baseline
   compatible.  Splits by row position after sorting; the gap prevents
   target-window overlap.  Simple and reproducible, but the split
   boundaries may fall in the middle of a monsoon season.

2. ``calendar_year_split`` — splits by calendar year (recommended for
   this dataset).  Each fold spans a full year, so each split has exactly
   one monsoon season.  This avoids the artificial imbalance that arises
   when a fraction split cuts a year mid-monsoon.

TRADE-OFF NOTE (documented here, not silently hidden)
-----------------------------------------------------
The fraction-based split (``chronological_split``) is kept for backwards
compatibility with the existing baseline script.  For research reporting,
prefer ``calendar_year_split`` so each fold covers a complete annual cycle.
See ``docs/baseline_evaluation_plan.md`` for the recommended year assignments.

SCALER / IMPUTER RULE
---------------------
Any scaler, imputer, or class-weight estimator must be fitted on the
TRAINING split only, then applied with ``transform()`` to validation and
test.  Fitting on all data or on val/test introduces preprocessing leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# 1. Fraction-based chronological split (original, kept for compatibility)
# ---------------------------------------------------------------------------

def chronological_split(
    df: pd.DataFrame,
    ts_col: str = "timestamp",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    gap_hours: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into train / validation / test by time (never shuffle).

    The DataFrame is sorted by ``ts_col`` before splitting.  A gap of
    ``gap_hours`` is removed from the start of both the validation and test
    sets to prevent target windows from one split overlapping the data in
    the next split.

    Parameters
    ----------
    df : pd.DataFrame
        Rows of hourly observations (already filtered to labelled rows).
    ts_col : str
        Name of the timestamp column.
    train_frac : float
        Fraction of rows to use for training (before the gap).
    val_frac : float
        Fraction of rows to use for validation (before the gap).
    gap_hours : int
        Minimum time gap between the end of one split and the start of the
        next.  Should equal or exceed the longest forecast horizon used
        (default 6 h = the longest standard horizon).

    Returns
    -------
    (train, val, test) DataFrames.

    Limitations
    -----------
    * The split boundary may fall in the middle of a monsoon season.
      Use ``calendar_year_split`` to avoid this.
    * When the validation slice is shorter than the gap, val (and
      consequently test) become empty DataFrames.  The caller must check
      for empty splits before training.
    """
    df = df.sort_values(ts_col).reset_index(drop=True)
    n = len(df)
    i = int(n * train_frac)
    j = int(n * (train_frac + val_frac))
    gap = pd.Timedelta(hours=gap_hours)

    train = df.iloc[:i]
    val   = df.iloc[i:j]
    val   = val[val[ts_col] >= train[ts_col].max() + gap]
    test  = df.iloc[j:]
    test  = test[test[ts_col] >= val[ts_col].max() + gap] if len(val) else pd.DataFrame(columns=df.columns)

    return train, val, test


# ---------------------------------------------------------------------------
# 2. Calendar-year split (recommended for this dataset)
# ---------------------------------------------------------------------------

def calendar_year_split(
    df: pd.DataFrame,
    ts_col: str = "timestamp",
    train_years: list[int] | None = None,
    val_years:   list[int] | None = None,
    test_years:  list[int] | None = None,
    gap_hours: int = 6,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split by calendar year so each fold covers one full monsoon season.

    Default year assignments follow ``docs/baseline_evaluation_plan.md``:
    * Train : 2020, 2021, 2022, 2023  (2020 has limited data but is included)
    * Val   : 2024
    * Test  : 2025, 2026

    A gap of ``gap_hours`` is removed from the start of val and test to
    prevent forecast windows from one split from touching the data of the
    next.

    Why this is better than the fraction-based split
    ------------------------------------------------
    About 82 % of thunderstorm hours fall in the monsoon season
    (June–September).  If the fraction boundary cuts mid-year, one split
    may contain the entire monsoon while the other does not.  Calendar-year
    splits guarantee that each split contains exactly the monsoon months it
    spans.

    Parameters
    ----------
    df : pd.DataFrame
    ts_col : str
        Timestamp column name.
    train_years, val_years, test_years : list of int or None
        Calendar years to assign to each split.  Pass ``None`` to use
        the defaults above.
    gap_hours : int
        Minimum gap between the last row of one split and the first row
        of the next (applied after selecting by year).

    Returns
    -------
    (train, val, test) DataFrames.
    """
    if train_years is None:
        train_years = [2020, 2021, 2022, 2023]
    if val_years is None:
        val_years = [2024]
    if test_years is None:
        test_years = [2025, 2026]

    df = df.sort_values(ts_col).reset_index(drop=True)
    year = df[ts_col].dt.year

    train = df[year.isin(train_years)].copy()
    val   = df[year.isin(val_years)].copy()
    test  = df[year.isin(test_years)].copy()

    gap = pd.Timedelta(hours=gap_hours)

    # Apply gap: drop val rows that are too close to the end of train.
    if len(train) and len(val):
        val = val[val[ts_col] >= train[ts_col].max() + gap]

    # Apply gap: drop test rows that are too close to the end of val.
    if len(val) and len(test):
        test = test[test[ts_col] >= val[ts_col].max() + gap]
    elif len(train) and len(test):
        # If val is empty, gap is from the end of train.
        test = test[test[ts_col] >= train[ts_col].max() + gap]

    return train, val, test


# ---------------------------------------------------------------------------
# 3. Split diagnostics
# ---------------------------------------------------------------------------

def split_summary(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    ts_col: str = "timestamp",
    target_col: str = "thunder_next_1h",
) -> dict:
    """Return a plain-English summary of the three splits.

    Useful for logging and for the experiment card.  Includes the date
    ranges, row counts, positive event counts, and class imbalance ratios.
    """
    def _describe(part, label):
        if len(part) == 0:
            return {f"{label}_rows": 0, f"{label}_positives": 0,
                    f"{label}_start": None, f"{label}_end": None}
        pos = int((part[target_col] == 1).sum()) if target_col in part.columns else None
        neg = int((part[target_col] == 0).sum()) if target_col in part.columns else None
        return {
            f"{label}_start":     str(part[ts_col].min().date()),
            f"{label}_end":       str(part[ts_col].max().date()),
            f"{label}_rows":      len(part),
            f"{label}_positives": pos,
            f"{label}_negatives": neg,
            f"{label}_imbalance": round(neg / pos, 1) if (pos and neg) else None,
        }

    out = {}
    out.update(_describe(train, "train"))
    out.update(_describe(val,   "val"))
    out.update(_describe(test,  "test"))
    return out


# ---------------------------------------------------------------------------
# 4. Classification metrics
# ---------------------------------------------------------------------------

def classification_report_dict(y_true, y_pred) -> dict:
    """Return precision / recall / F1 / confusion matrix for the positive class.

    Uses scikit-learn.  Returns zero-division-safe values (0.0 when there
    are no predicted or true positives).

    Parameters
    ----------
    y_true : array-like of int (0 or 1)
        Ground-truth labels.  Must NOT contain NaN (drop before calling).
    y_pred : array-like of int (0 or 1)
        Model predictions.
    """
    from sklearn.metrics import (
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )
    return {
        "precision":        precision_score(y_true, y_pred, zero_division=0),
        "recall":           recall_score(y_true, y_pred, zero_division=0),
        "f1":               f1_score(y_true, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def precision_recall_curve_data(y_true, y_score) -> dict:
    """Return precision, recall, thresholds, and average precision.

    Use for plotting the precision-recall curve and selecting the
    classification threshold on the VALIDATION set only.
    """
    from sklearn.metrics import average_precision_score, precision_recall_curve
    p, r, thr = precision_recall_curve(y_true, y_score)
    return {
        "precision":         p,
        "recall":            r,
        "thresholds":        thr,
        "average_precision": average_precision_score(y_true, y_score),
    }


# ---------------------------------------------------------------------------
# 5. Persistence baseline, event-level metrics, and block-bootstrap CIs
# ---------------------------------------------------------------------------

def persistence_predictions(
    thunder_flag: pd.Series,
    origin_timestamps: pd.DatetimeIndex | pd.Series | list,
    *,
    allow_nan: bool = False,
) -> np.ndarray:
    """Return 1-h persistence baseline predictions ("prior hour had thunder").

    For a 1-hour-ahead target at forecast origin ``t`` (which asks whether a
    thunderstorm occurs at ``t + 1 h``), hour ``t`` is the hour immediately
    prior to the target hour.  Persistence predicts ``1`` when ``thunder_flag``
    at ``t`` equals ``1``, and ``0`` when ``thunder_flag`` at ``t`` equals ``0``.

    Parameters
    ----------
    thunder_flag : pd.Series
        1.0 / 0.0 / NaN series indexed by regular hourly ``DatetimeIndex``
        (e.g. ``hourly_regular(...)["thunder"]``).
    origin_timestamps : DatetimeIndex, Series, or list of timestamps
        Forecast origin timestamps matching the evaluated split.
    allow_nan : bool
        If False (default), raises ``ValueError`` when any origin timestamp
        has ``NaN`` in ``thunder_flag`` so unobserved hours are never silently
        assumed negative.
    """
    if not isinstance(thunder_flag.index, pd.DatetimeIndex):
        raise ValueError("thunder_flag must have a DatetimeIndex.")

    idx = pd.DatetimeIndex(origin_timestamps)
    aligned = thunder_flag.reindex(idx)
    if aligned.isna().any():
        if not allow_nan:
            n_missing = int(aligned.isna().sum())
            raise ValueError(
                f"{n_missing} origin timestamp(s) have NaN/unobserved prior-hour "
                "thunder flags. Unobserved hours must not be assumed negative."
            )
        aligned = aligned.fillna(0.0)
    return (aligned.to_numpy(dtype=float) == 1.0).astype(int)


def hourly_classification_metrics(
    y_true,
    y_pred,
    y_prob=None,
) -> dict:
    """Compute hour-level confusion counts, precision, recall, F1, and PR-AUC.

    ``pr_auc`` is returned as ``None`` when ``y_prob`` is ``None`` (such as
    for deterministic binary rules like persistence) or when ``y_true`` has no
    positive examples.
    """
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    n_pos = int(yt.sum())
    n_neg = int((yt == 0).sum())
    cm = confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    pr_auc = None
    if y_prob is not None and n_pos > 0:
        scores = np.asarray(y_prob, dtype=float)
        if not np.isnan(scores).any():
            pr_auc = round(float(average_precision_score(yt, scores)), 4)

    return {
        "precision":      round(float(precision_score(yt, yp, zero_division=0)), 4),
        "recall":         round(float(recall_score(yt, yp, zero_division=0)), 4),
        "f1":             round(float(f1_score(yt, yp, zero_division=0)), 4),
        "pr_auc":         pr_auc,
        "false_alarms":   fp,
        "missed_events":  fn,
        "true_positives": tp,
        "true_negatives": tn,
        "n_positive":     n_pos,
        "n_negative":     n_neg,
    }


def _cluster_sorted_hours(hours: np.ndarray, quiet_hours: int) -> list[tuple[int, int]]:
    """Group sorted integer hours into contiguous spells separated by > quiet_hours."""
    if len(hours) == 0:
        return []
    starts = [int(hours[0])]
    ends: list[int] = []
    for i in range(1, len(hours)):
        if int(hours[i]) - int(hours[i - 1]) > quiet_hours:
            ends.append(int(hours[i - 1]))
            starts.append(int(hours[i]))
    ends.append(int(hours[-1]))
    return list(zip(starts, ends))


def _evaluate_events_int_hours(
    true_hours: np.ndarray,
    pred_hours: np.ndarray,
    quiet_hours: int = 3,
    lead_tolerance_h: int = 0,
) -> dict:
    """Core event-level evaluator operating on sorted integer hour arrays.

    Sharing this exact helper between ``evaluate_events`` and the block
    bootstrap ensures point estimates and bootstrap replicates follow
    identical definitions.
    """
    true_spells = _cluster_sorted_hours(true_hours, quiet_hours)
    pred_episodes = _cluster_sorted_hours(pred_hours, quiet_hours)

    n_events = len(true_spells)
    n_alarm_episodes = len(pred_episodes)

    event_hits = 0
    onset_hits = 0
    detection_offsets: list[int] = []

    for s_start, s_end in true_spells:
        win_start = s_start - lead_tolerance_h
        # Find predicted positive hours within [s_start - lead_tolerance_h, s_end]
        lo = int(np.searchsorted(pred_hours, win_start, side="left"))
        hi = int(np.searchsorted(pred_hours, s_end, side="right"))
        if hi > lo:
            event_hits += 1
            first_hit_hour = int(pred_hours[lo])
            detection_offsets.append(first_hit_hour - s_start)
            # Onset hit checks specifically whether the first storm hour s_start is flagged
            o_lo = int(np.searchsorted(pred_hours, s_start, side="left"))
            if o_lo < len(pred_hours) and int(pred_hours[o_lo]) == s_start:
                onset_hits += 1

    matched_alarm_episodes = 0
    for a_start, a_end in pred_episodes:
        # Matched if episode [a_start, a_end] overlaps any [s_start - lead_tolerance_h, s_end]
        for s_start, s_end in true_spells:
            if a_end >= (s_start - lead_tolerance_h) and a_start <= s_end:
                matched_alarm_episodes += 1
                break

    event_misses = n_events - event_hits
    false_alarm_episodes = n_alarm_episodes - matched_alarm_episodes
    event_recall = (event_hits / n_events) if n_events > 0 else 0.0
    event_precision = (
        matched_alarm_episodes / n_alarm_episodes
    ) if n_alarm_episodes > 0 else 0.0
    event_f1 = (
        2.0 * event_precision * event_recall / (event_precision + event_recall)
        if (event_precision + event_recall) > 0
        else 0.0
    )
    onset_hit_rate = (onset_hits / n_events) if n_events > 0 else 0.0

    return {
        "n_events":               n_events,
        "event_hits":             event_hits,
        "event_misses":           event_misses,
        "event_recall":           round(float(event_recall), 4),
        "onset_hits":             onset_hits,
        "onset_hit_rate":         round(float(onset_hit_rate), 4),
        "n_alarm_episodes":       n_alarm_episodes,
        "matched_alarm_episodes": matched_alarm_episodes,
        "false_alarm_episodes":   false_alarm_episodes,
        "event_precision":        round(float(event_precision), 4),
        "event_f1":               round(float(event_f1), 4),
        "mean_detection_offset_hours": (
            round(float(np.mean(detection_offsets)), 2) if detection_offsets else None
        ),
        "median_detection_offset_hours": (
            round(float(np.median(detection_offsets)), 2) if detection_offsets else None
        ),
        "quiet_hours":            int(quiet_hours),
        "lead_tolerance_h":       int(lead_tolerance_h),
    }


def _to_int_hours(timestamps: pd.DatetimeIndex, horizon_h: int) -> np.ndarray:
    """Convert forecast-origin DatetimeIndex into integer target hours since epoch."""
    target_ns = (timestamps + pd.Timedelta(hours=horizon_h)).as_unit("ns").asi8
    return (target_ns // 3_600_000_000_000).astype(np.int64)


def evaluate_events(
    origin_timestamps,
    y_true,
    y_pred,
    *,
    horizon_h: int = 1,
    quiet_hours: int = 3,
    lead_tolerance_h: int = 0,
) -> dict:
    """Evaluate contiguous storm-spell detection and false-alarm episodes.

    Definitions
    -----------
    * **Target hours**: ``target_ts = origin_timestamps + horizon_h`` (the
      actual hour being verified/predicted).
    * **Storm spell (true event)**: contiguous cluster of ``y_true == 1``
      target hours where consecutive storm hours are separated by at most
      ``quiet_hours`` (default 3 h, matching ``analysis.thunder_onsets``).
    * **Alarm episode**: contiguous cluster of ``y_pred == 1`` target hours
      separated by at most ``quiet_hours``.
    * **Event hit**: a true storm spell ``[s_start, s_end]`` is counted as
      detected when at least one ``y_pred == 1`` falls in
      ``[s_start - lead_tolerance_h, s_end]``.
    * **Onset hit**: a true storm spell where ``y_pred == 1`` specifically on
      its first storm hour ``s_start`` (predicted at ``s_start - horizon_h``).
    * **False-alarm episode**: a predicted alarm episode that does not overlap
      any true storm spell window ``[s_start - lead_tolerance_h, s_end]``.
    * **Detection offset (hours)**: for detected spells,
      ``first_alarm_in_window - s_start`` (``0.0`` = caught at onset;
      ``> 0`` = caught after onset; ``< 0`` = early warning).
    """
    ts = pd.DatetimeIndex(origin_timestamps)
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    target_hours = _to_int_hours(ts, horizon_h=horizon_h)

    true_hours = np.sort(target_hours[yt == 1])
    pred_hours = np.sort(target_hours[yp == 1])
    return _evaluate_events_int_hours(
        true_hours, pred_hours,
        quiet_hours=quiet_hours,
        lead_tolerance_h=lead_tolerance_h,
    )


def assign_event_preserving_day_blocks(
    origin_timestamps,
    y_true,
    *,
    horizon_h: int = 1,
    quiet_hours: int = 3,
) -> np.ndarray:
    """Assign integer cluster IDs so days and midnight-crossing spells stay intact.

    Each row starts in the block of its forecast-origin calendar date.
    Whenever a contiguous true storm spell (gap <= ``quiet_hours`` on
    ``target_ts = origin + horizon_h``) touches multiple calendar dates
    (e.g. a storm crossing 23:00 -> 00:00), those dates are merged into the
    same block.  Using the same block IDs across all models gives fair,
    paired block-bootstrap confidence intervals.
    """
    ts = pd.DatetimeIndex(origin_timestamps)
    yt = np.asarray(y_true, dtype=int)
    dates = ts.normalize()
    unique_dates, date_codes = np.unique(dates.asi8, return_inverse=True)

    parent = np.arange(len(unique_dates), dtype=int)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    pos_idx = np.where(yt == 1)[0]
    if len(pos_idx) > 1:
        target_hours = _to_int_hours(ts, horizon_h=horizon_h)
        order = pos_idx[np.argsort(target_hours[pos_idx])]
        for i in range(1, len(order)):
            cur, prev = order[i], order[i - 1]
            if target_hours[cur] - target_hours[prev] <= quiet_hours:
                _union(int(date_codes[prev]), int(date_codes[cur]))

    roots = np.array([_find(c) for c in date_codes], dtype=int)
    _, block_ids = np.unique(roots, return_inverse=True)
    return block_ids


def _fast_auc_pr(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    """Fast average_precision_score wrapper returning None when undefined."""
    n_pos = int(y_true.sum())
    if n_pos == 0 or n_pos == len(y_true):
        return None
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y_true, y_score))


def block_bootstrap_confidence_intervals(
    origin_timestamps,
    y_true,
    y_pred,
    y_prob=None,
    *,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    random_state: int = 42,
    horizon_h: int = 1,
    quiet_hours: int = 3,
    lead_tolerance_h: int = 0,
    block_ids: np.ndarray | None = None,
) -> dict:
    """Compute block-bootstrap percentile confidence intervals on test metrics.

    Resamples event-preserving calendar-date blocks (from
    ``assign_event_preserving_day_blocks``) with replacement using a fixed
    random seed.  Each resampled block is placed on a shifted non-overlapping
    synthetic timeline so within-block storms remain intact while separate
    resampled draws never merge artificially.

    Returns a dict with ``n_bootstrap``, ``n_blocks``, ``ci_level``,
    ``random_state``, and ``metrics`` mapping each metric name to
    ``{"point": ..., "ci_low": ..., "ci_high": ..., "std": ...}``.
    """
    ts = pd.DatetimeIndex(origin_timestamps)
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    scores = None if y_prob is None else np.asarray(y_prob, dtype=float)
    if scores is not None and np.isnan(scores).any():
        scores = None

    if block_ids is None:
        block_ids = assign_event_preserving_day_blocks(
            ts, yt, horizon_h=horizon_h, quiet_hours=quiet_hours
        )
    else:
        block_ids = np.asarray(block_ids, dtype=int)

    target_hours = _to_int_hours(ts, horizon_h=horizon_h)
    unique_blocks = np.unique(block_ids)
    n_blocks = len(unique_blocks)

    # Pre-slice per-block arrays so the bootstrap loop is lightweight
    blk_yt: list[np.ndarray] = []
    blk_yp: list[np.ndarray] = []
    blk_sc: list[np.ndarray] | None = [] if scores is not None else None
    blk_true_rel_h: list[np.ndarray] = []
    blk_pred_rel_h: list[np.ndarray] = []
    max_span_h = 24

    for b in unique_blocks:
        mask = block_ids == b
        b_hours = target_hours[mask]
        b_min_h = int(b_hours.min())
        max_span_h = max(max_span_h, int(b_hours.max() - b_min_h) + 1)
        b_yt = yt[mask]
        b_yp = yp[mask]
        blk_yt.append(b_yt)
        blk_yp.append(b_yp)
        if blk_sc is not None and scores is not None:
            blk_sc.append(scores[mask])
        rel_h = b_hours - b_min_h
        blk_true_rel_h.append(np.sort(rel_h[b_yt == 1]))
        blk_pred_rel_h.append(np.sort(rel_h[b_yp == 1]))

    stride_h = max_span_h + max(quiet_hours, lead_tolerance_h) + 24

    # Point estimates on full test split
    pt_hourly = hourly_classification_metrics(yt, yp, scores)
    pt_event = evaluate_events(
        ts, yt, yp,
        horizon_h=horizon_h,
        quiet_hours=quiet_hours,
        lead_tolerance_h=lead_tolerance_h,
    )

    metric_keys = [
        "precision", "recall", "f1", "pr_auc",
        "event_precision", "event_recall", "event_f1", "onset_hit_rate",
    ]
    samples: dict[str, list[float]] = {k: [] for k in metric_keys}

    rng = np.random.default_rng(random_state)
    offsets = np.arange(n_blocks, dtype=np.int64) * stride_h

    for _ in range(n_bootstrap):
        draw = rng.integers(0, n_blocks, size=n_blocks)
        d_yt = np.concatenate([blk_yt[idx] for idx in draw])
        d_yp = np.concatenate([blk_yp[idx] for idx in draw])

        tp = int(((d_yt == 1) & (d_yp == 1)).sum())
        fp = int(((d_yt == 0) & (d_yp == 1)).sum())
        fn = int(((d_yt == 1) & (d_yp == 0)).sum())
        p_h = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r_h = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_h = (2.0 * p_h * r_h / (p_h + r_h)) if (p_h + r_h) > 0 else 0.0

        samples["precision"].append(p_h)
        samples["recall"].append(r_h)
        samples["f1"].append(f1_h)

        if blk_sc is not None:
            d_sc = np.concatenate([blk_sc[idx] for idx in draw])
            ap = _fast_auc_pr(d_yt, d_sc)
            if ap is not None:
                samples["pr_auc"].append(ap)

        # Event metrics on shifted timeline
        th_parts = [blk_true_rel_h[idx] + offsets[slot]
                    for slot, idx in enumerate(draw) if len(blk_true_rel_h[idx])]
        ph_parts = [blk_pred_rel_h[idx] + offsets[slot]
                    for slot, idx in enumerate(draw) if len(blk_pred_rel_h[idx])]
        d_true_h = np.concatenate(th_parts) if th_parts else np.empty(0, dtype=np.int64)
        d_pred_h = np.concatenate(ph_parts) if ph_parts else np.empty(0, dtype=np.int64)
        ev = _evaluate_events_int_hours(
            d_true_h, d_pred_h,
            quiet_hours=quiet_hours,
            lead_tolerance_h=lead_tolerance_h,
        )
        samples["event_precision"].append(ev["event_precision"])
        samples["event_recall"].append(ev["event_recall"])
        samples["event_f1"].append(ev["event_f1"])
        samples["onset_hit_rate"].append(ev["onset_hit_rate"])

    alpha = 1.0 - ci
    q_lo = 100.0 * (alpha / 2.0)
    q_hi = 100.0 * (1.0 - alpha / 2.0)

    point_lookup = {
        "precision":       pt_hourly["precision"],
        "recall":          pt_hourly["recall"],
        "f1":              pt_hourly["f1"],
        "pr_auc":          pt_hourly["pr_auc"],
        "event_precision": pt_event["event_precision"],
        "event_recall":    pt_event["event_recall"],
        "event_f1":        pt_event["event_f1"],
        "onset_hit_rate":  pt_event["onset_hit_rate"],
    }

    summary: dict[str, dict] = {}
    for k in metric_keys:
        vals = samples[k]
        pt_val = point_lookup[k]
        if pt_val is None or len(vals) == 0:
            summary[k] = {
                "point": None,
                "ci_low": None,
                "ci_high": None,
                "std": None,
                "n_valid_draws": 0,
            }
        else:
            arr = np.asarray(vals, dtype=float)
            summary[k] = {
                "point":         round(float(pt_val), 4),
                "ci_low":        round(float(np.percentile(arr, q_lo)), 4),
                "ci_high":       round(float(np.percentile(arr, q_hi)), 4),
                "std":           round(float(np.std(arr, ddof=1)), 4),
                "n_valid_draws": len(vals),
            }

    return {
        "method":       "event-preserving calendar-day block bootstrap",
        "n_bootstrap":  int(n_bootstrap),
        "n_blocks":     int(n_blocks),
        "ci_level":     float(ci),
        "random_state": int(random_state),
        "metrics":      summary,
    }


# ---------------------------------------------------------------------------
# 6. SHAP plan (implemented in scripts/shap_analysis.py and run_pipeline_opt_a.py)
# ---------------------------------------------------------------------------

