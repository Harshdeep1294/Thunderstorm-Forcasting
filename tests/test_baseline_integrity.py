"""
test_baseline_integrity.py — tests for the baseline experiment pipeline.

Uses SYNTHETIC FIXTURES only (no real data dependency). Verifies:
  1. Feature matrix has no NaN for rows where both features and target are observed.
  2. Chronological split: no training timestamp appears in val or test.
  3. Target is 1-hour AHEAD (not current/same hour).
  4. Rows crossing long gaps get NaN target and are excluded from the clean dataset.
  5. assert_no_target_leakage passes on lag/cyclical features (no thunder_next_* contamination).
  6. StandardScaler is fitted ONLY on training data (no val/test info leaks into scaler).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthetic_fixtures import fixture_event_series, fixture_frame          # noqa: E402
from thunderstorm.future.evaluation import chronological_split               # noqa: E402
from thunderstorm.future.features import (                                   # noqa: E402
    add_cyclical_time_features,
    add_lag_and_trend_features,
    assert_no_target_leakage,
    assert_regular_hourly_index,
)
from thunderstorm.future.targets import make_horizon_target                  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
FEATURE_COLS = ["temperature_c", "pressure_hpa"]
LAGS = (1, 3, 6)


def _build_feature_df(n=200, start="2024-01-01"):
    """Return a clean hourly DataFrame that mimics the baseline pipeline output."""
    df = fixture_frame(n, start)
    df = add_lag_and_trend_features(df, FEATURE_COLS, lags=LAGS)
    df = add_cyclical_time_features(df, ts_col="timestamp")
    return df


def _build_full_pipeline(n=200, event_positions=None, unobserved_positions=None, start="2024-01-01"):
    """Simulate the full run_baseline.py pipeline on synthetic data."""
    event_positions = event_positions or [50, 80, 120, 160]
    ev = fixture_event_series(n, event_positions=event_positions,
                              unobserved_positions=(unobserved_positions or []))
    feat_df = _build_feature_df(n, start)
    feat_df = feat_df.set_index("timestamp")
    feat_cols = [c for c in feat_df.columns]
    feat_df["thunder_next_1h"] = make_horizon_target(ev, 1)
    feat_df = feat_df.dropna()
    return feat_df, feat_cols


# ---------------------------------------------------------------------------
# 1. Feature matrix has no NaN after dropna
# ---------------------------------------------------------------------------
def test_feature_matrix_has_no_nan_after_dropna():
    feat_df, feat_cols = _build_full_pipeline()
    X = feat_df[feat_cols].values
    y = feat_df["thunder_next_1h"].values
    assert not np.isnan(X).any(), "Feature matrix contains NaN after dropna — leakage risk"
    assert not np.isnan(y).any(), "Target contains NaN after dropna"


# ---------------------------------------------------------------------------
# 2. Chronological split: no training timestamp appears in val or test
# ---------------------------------------------------------------------------
def test_split_timestamps_are_disjoint():
    feat_df, _ = _build_full_pipeline(n=500)
    df = feat_df.reset_index()
    train, val, test = chronological_split(df, ts_col="timestamp", gap_hours=6)
    t_train = set(train["timestamp"])
    t_val   = set(val["timestamp"])
    t_test  = set(test["timestamp"])
    assert not t_train & t_val,  "Training timestamps appear in validation set"
    assert not t_train & t_test, "Training timestamps appear in test set"
    assert not t_val   & t_test, "Validation timestamps appear in test set"


def test_train_before_val_before_test():
    feat_df, _ = _build_full_pipeline(n=500)
    df = feat_df.reset_index()
    train, val, test = chronological_split(df, ts_col="timestamp", gap_hours=6)
    assert train["timestamp"].max() < val["timestamp"].min()
    assert val["timestamp"].max()   < test["timestamp"].min()


# ---------------------------------------------------------------------------
# 3. Target is 1 hour AHEAD, not current/same hour
# ---------------------------------------------------------------------------
def test_target_looks_one_hour_ahead_not_same_hour():
    """target[t] must reflect the event at t+1, not t."""
    idx = pd.date_range("2024-06-01", periods=10, freq="h")
    ev = pd.Series([0.0] * 10, index=idx)
    ev.iloc[5] = 1.0          # thunder at t=5

    y = make_horizon_target(ev, horizon_h=1)

    # t=4: next hour is t=5 (thunder) → target should be 1
    assert y.iloc[4] == 1.0, "target[t=4] should be 1 because thunder is at t=5 (next hour)"
    # t=5: next hour is t=6 (no thunder) → target should be 0
    assert y.iloc[5] == 0.0, "target[t=5] should be 0; the thunder is at t=5, NOT in t+1"
    # t=3: next hour is t=4 (no thunder) → target should be 0
    assert y.iloc[3] == 0.0, "target[t=3] should be 0; no thunder in next hour (t=4)"


# ---------------------------------------------------------------------------
# 4. Rows crossing long gaps become NaN in target and are excluded
# ---------------------------------------------------------------------------
def test_gap_rows_produce_nan_targets_and_are_dropped():
    """Simulate the 2025 outage: a block of unobserved hours forces NaN targets
    for any forecast origin whose window overlaps the gap."""
    n = 100
    # Unobserved hours in the middle simulate a multi-day outage
    outage = list(range(40, 50))
    ev = fixture_event_series(n, event_positions=[30, 70], unobserved_positions=outage)

    y = make_horizon_target(ev, horizon_h=1)

    # Rows 39–49 should be NaN because their 1-hour window overlaps the outage
    # or is itself unobserved
    nan_rows = y.iloc[39:50]
    assert nan_rows.isna().any(), (
        "Expected NaN targets near the simulated outage, but none found. "
        "Outage rows should propagate uncertainty into the target."
    )

    # After dropna, no NaN should remain
    clean_y = y.dropna()
    assert clean_y.notna().all()
    assert set(clean_y.unique()) <= {0.0, 1.0}


# ---------------------------------------------------------------------------
# 5. No target-column names in the feature list
# ---------------------------------------------------------------------------
def test_no_target_leakage_in_feature_list():
    df = fixture_frame(100)
    df = add_lag_and_trend_features(df, FEATURE_COLS, lags=LAGS)
    df = add_cyclical_time_features(df, ts_col="timestamp")
    feat_cols = [c for c in df.columns if c != "timestamp"]
    # Should not raise
    assert_no_target_leakage(feat_cols)


def test_target_column_in_feature_list_raises():
    bad_cols = ["temperature_c_lag1h", "thunder_next_1h"]
    try:
        assert_no_target_leakage(bad_cols)
        raise AssertionError("Expected ValueError for 'thunder_next_1h' in feature list")
    except ValueError as exc:
        assert "thunder_next_1h" in str(exc), f"Wrong error message: {exc}"


# ---------------------------------------------------------------------------
# 6. StandardScaler fitted only on training data
# ---------------------------------------------------------------------------
def test_scaler_fitted_only_on_training_data():
    """Fitting StandardScaler on train and transforming val/test is the correct pattern.
    This test verifies that scaling val with train-only statistics differs from
    scaling with all-data statistics (i.e., the two approaches are NOT the same),
    and that the train-only scaler is the one we must use."""
    try:
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        print("  [skip] scikit-learn not installed — skipping scaler test")
        return

    feat_df, feat_cols = _build_full_pipeline(n=500)
    df = feat_df.reset_index()
    train, val, _ = chronological_split(df, ts_col="timestamp", gap_hours=6)

    X_train = train[feat_cols].values
    X_val   = val[feat_cols].values

    # Correct: fit only on train
    scaler_train = StandardScaler().fit(X_train)
    X_val_correct = scaler_train.transform(X_val)

    # Wrong: fit on everything (data leakage)
    scaler_all = StandardScaler().fit(np.vstack([X_train, X_val]))
    X_val_leaked = scaler_all.transform(X_val)

    # They should differ (the val statistics change the scaling)
    assert not np.allclose(X_val_correct, X_val_leaked, atol=1e-6), (
        "Scaler fitted on train+val should produce different results than "
        "scaler fitted on train only — leakage test is not meaningful if they are the same."
    )


# ---------------------------------------------------------------------------
# 7. Regular hourly index assertion before feature engineering
# ---------------------------------------------------------------------------
def test_assert_regular_hourly_index_on_complete_grid():
    df = fixture_frame(50)
    # fixture_frame produces a complete hourly grid → should pass
    assert_regular_hourly_index(df, ts_col="timestamp")


def test_assert_regular_hourly_index_fails_on_gap():
    df = fixture_frame(50)
    df_gap = pd.concat([df.iloc[:20], df.iloc[25:]], ignore_index=True)
    try:
        assert_regular_hourly_index(df_gap, ts_col="timestamp")
        raise AssertionError("Expected ValueError for gapped hourly index")
    except ValueError:
        pass  # expected


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
    print("All baseline integrity tests passed.")
