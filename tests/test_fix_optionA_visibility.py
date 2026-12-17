"""
Tests for Option A — visibility_m exclusion.

Verifies:
1. No visibility_m feature appears in the feature list when CANDIDATE_FEATURE_COLS
   excludes it.
2. After dropna(), rows from April–October 2026 survive (the whole point of Option A).
3. feature count is 46 (6 base × 7 derived + 4 cyclical).
4. assert_no_target_leakage passes on the Option A feature list.
5. The pipeline produces a test set that extends past 2026-05-27.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thunderstorm.config import PRIMARY_DATASET
from thunderstorm.future.features import (
    add_cyclical_time_features,
    add_lag_and_trend_features,
    assert_no_target_leakage,
)

# Option A base columns (visibility_m excluded)
OPTION_A_COLS = [
    "temperature_c", "dew_point_c", "humidity_pct",
    "pressure_hpa", "wind_speed_kmh", "wind_direction_deg",
]
LAG_HOURS = (1, 3, 6)
EXPECTED_N_FEATURES = 46   # 6 × 7 + 4


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def option_a_features():
    """Build the full Option A feature list from a minimal synthetic DataFrame."""
    n = 20
    timestamps = pd.date_range("2020-01-01", periods=n, freq="h")
    data = {"timestamp": timestamps}
    for c in OPTION_A_COLS:
        data[c] = np.random.default_rng(42).uniform(0, 1, n)
    df = pd.DataFrame(data)
    df = add_lag_and_trend_features(df, OPTION_A_COLS, lags=LAG_HOURS)
    df = add_cyclical_time_features(df, ts_col="timestamp")
    feat_cols = [c for c in df.columns if c != "timestamp"]
    return feat_cols


@pytest.fixture(scope="module")
def processed_data_available():
    return PRIMARY_DATASET.exists()


# ---------------------------------------------------------------------------
# 1. No visibility_m in feature list
# ---------------------------------------------------------------------------
class TestNoVisibilityFeatures:

    def test_no_visibility_in_base_cols(self):
        assert "visibility_m" not in OPTION_A_COLS, (
            "visibility_m must not be in OPTION_A_COLS"
        )

    def test_no_visibility_derived_cols(self, option_a_features):
        vis_cols = [c for c in option_a_features if "visibility" in c.lower()]
        assert vis_cols == [], (
            f"visibility-derived features found in Option A feature list: {vis_cols}"
        )

    def test_feature_count_is_46(self, option_a_features):
        assert len(option_a_features) == EXPECTED_N_FEATURES, (
            f"Expected {EXPECTED_N_FEATURES} features, got {len(option_a_features)}. "
            f"Features: {option_a_features}"
        )

    def test_no_target_leakage(self, option_a_features):
        """assert_no_target_leakage must pass silently (no present_weather, no thunder)."""
        assert_no_target_leakage(option_a_features)   # raises if leakage detected


# ---------------------------------------------------------------------------
# 2. 2026 rows survive dropna() with Option A features
# ---------------------------------------------------------------------------
class TestOptionA2026Survival:
    """
    These tests use the actual processed dataset.
    They are skipped gracefully if the dataset is not present.
    """

    def _build_feature_df(self):
        """Build feature DataFrame (Option A) from the real processed dataset."""
        from thunderstorm.analysis import hourly_regular
        from thunderstorm.data_loader import load_weather_csv
        from thunderstorm.future.targets import make_horizon_target

        df_raw, _ = load_weather_csv(str(PRIMARY_DATASET))
        feat_cols = [c for c in OPTION_A_COLS if c in df_raw.columns]
        h = hourly_regular(df_raw, feat_cols)

        y_all = make_horizon_target(h["thunder"], horizon_h=1)

        h_df = h[feat_cols].reset_index()
        h_df.columns = ["timestamp"] + feat_cols
        h_df = add_lag_and_trend_features(h_df, feat_cols, lags=LAG_HOURS)
        h_df = add_cyclical_time_features(h_df, ts_col="timestamp")
        h_df = h_df.set_index("timestamp")
        h_df["thunder_next_1h"] = y_all
        return h_df

    def test_2026_rows_survive(self, processed_data_available):
        if not processed_data_available:
            pytest.skip("Processed dataset not available")
        h_df = self._build_feature_df()
        h_clean = h_df.dropna()
        h_2026 = h_clean[h_clean.index >= "2026-01-01"]
        assert len(h_2026) > 1000, (
            f"Expected >1000 2026 rows after dropna() with Option A, got {len(h_2026)}. "
            "Check that visibility_m is not in the feature set."
        )

    def test_test_set_extends_past_may_2026(self, processed_data_available):
        if not processed_data_available:
            pytest.skip("Processed dataset not available")
        from thunderstorm.future.evaluation import calendar_year_split
        h_df = self._build_feature_df()
        h_clean = h_df.dropna()
        h_reset = h_clean.reset_index()
        h_reset.columns = ["timestamp"] + list(h_reset.columns[1:])
        _, _, test_df = calendar_year_split(h_reset, ts_col="timestamp", gap_hours=6)
        test_end = test_df["timestamp"].max()
        assert test_end > pd.Timestamp("2026-05-31"), (
            f"Test set ends at {test_end} — expected to extend beyond May 2026 with Option A. "
            "Check visibility_m exclusion."
        )

    def test_no_visibility_in_actual_feature_cols(self, processed_data_available):
        if not processed_data_available:
            pytest.skip("Processed dataset not available")
        h_df = self._build_feature_df()
        all_cols = [c for c in h_df.columns if c != "thunder_next_1h"]
        vis_cols = [c for c in all_cols if "visibility" in c.lower()]
        assert vis_cols == [], (
            f"visibility columns found in feature DataFrame: {vis_cols}"
        )

    def test_monsoon_2026_rows_in_test(self, processed_data_available):
        """Jun-Sep 2026 should have rows in the test split with Option A."""
        if not processed_data_available:
            pytest.skip("Processed dataset not available")
        from thunderstorm.future.evaluation import calendar_year_split
        h_df = self._build_feature_df()
        h_clean = h_df.dropna()
        h_reset = h_clean.reset_index()
        h_reset.columns = ["timestamp"] + list(h_reset.columns[1:])
        _, _, test_df = calendar_year_split(h_reset, ts_col="timestamp", gap_hours=6)
        monsoon_2026 = test_df[
            (test_df["timestamp"].dt.year == 2026) &
            (test_df["timestamp"].dt.month.isin([6, 7, 8, 9]))
        ]
        assert len(monsoon_2026) > 100, (
            f"Expected >100 monsoon 2026 test rows, got {len(monsoon_2026)}. "
            "Option A should retain Jun-Sep 2026 data."
        )
