"""
Tests for Model v2 issue-time thunder-state features and updated leakage guard.

Verifies:
1. thunder_now, thunder_lag1h, thunder_lag3h, hours_since_last_thunder are
   computed accurately and preserve NaN on unobserved hours (never 0).
2. hours_since_last_thunder caps cleanly at cap_hours without peeking into > t.
3. Strict zero-future-leakage: altering any thunder/weather values strictly
   after origin t leaves all 4 issue-time features at <= t bit-for-bit equal;
   truncated history equals full history up to the truncation point.
4. assert_no_target_leakage deliberately permits the 4 issue-time thunder
   features when allow_issue_time_thunder=True, rejects them when False,
   and still strictly rejects target_*, thunder_next_*, raw thunder, and
   present_weather.
5. Model v2 comparison JSON (if present) verifies 50 features and 12,224 test
   rows matching Option A v1.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thunderstorm.config import REPORTS  # noqa: E402
from thunderstorm.future.features import (  # noqa: E402
    ISSUE_TIME_THUNDER_FEATURES,
    add_issue_time_thunder_features,
    assert_no_target_leakage,
)


class TestIssueTimeThunderFeatures:

    def test_exact_values_and_unobserved_stays_nan(self):
        idx = pd.date_range("2025-06-01 00:00", periods=10, freq="h")
        # Storm at hour 2 and hour 6; hour 4 is unobserved (NaN)
        th = pd.Series([0.0, 0.0, 1.0, 0.0, np.nan, 0.0, 1.0, 0.0, 0.0, 0.0], index=idx)
        df = pd.DataFrame({"timestamp": idx, "temperature_c": 30.0})

        out = add_issue_time_thunder_features(df, th, ts_col="timestamp", cap_hours=72)

        # thunder_now preserves NaN at index 4
        assert out["thunder_now"].iloc[2] == 1.0
        assert out["thunder_now"].iloc[3] == 0.0
        assert np.isnan(out["thunder_now"].iloc[4])

        # lag1h and lag3h shift accurately and preserve NaN propagation
        assert out["thunder_lag1h"].iloc[3] == 1.0
        assert np.isnan(out["thunder_lag1h"].iloc[5])   # t-1 was index 4 (NaN)
        assert out["thunder_lag3h"].iloc[5] == 1.0      # t-3 was index 2 (1.0)
        assert np.isnan(out["thunder_lag3h"].iloc[7])   # t-3 was index 4 (NaN)

        # hours_since_last_thunder: before any storm -> capped at 72; at storm -> 0; NaN stays NaN
        assert out["hours_since_last_thunder"].iloc[0] == 72.0
        assert out["hours_since_last_thunder"].iloc[1] == 72.0
        assert out["hours_since_last_thunder"].iloc[2] == 0.0
        assert out["hours_since_last_thunder"].iloc[3] == 1.0
        assert np.isnan(out["hours_since_last_thunder"].iloc[4])
        assert out["hours_since_last_thunder"].iloc[5] == 3.0   # storm at idx 2 -> 5-2 = 3h ago
        assert out["hours_since_last_thunder"].iloc[6] == 0.0
        assert out["hours_since_last_thunder"].iloc[9] == 3.0

    def test_cap_hours_respected(self):
        idx = pd.date_range("2025-01-01 00:00", periods=100, freq="h")
        th = pd.Series(0.0, index=idx)
        th.iloc[5] = 1.0
        df = pd.DataFrame({"timestamp": idx})
        out = add_issue_time_thunder_features(df, th, cap_hours=72)
        assert out["hours_since_last_thunder"].iloc[77] == 72.0
        assert out["hours_since_last_thunder"].iloc[99] == 72.0

    def test_zero_future_leakage_on_thunder_alteration_and_truncation(self):
        idx = pd.date_range("2025-06-01 00:00", periods=40, freq="h")
        rng = np.random.default_rng(7)
        th = pd.Series(rng.choice([0.0, 1.0], size=40, p=[0.85, 0.15]), index=idx)
        df = pd.DataFrame({"timestamp": idx, "temperature_c": rng.normal(30, 2, size=40)})

        m = 20  # origin = row 19; mutate everything from row 20 onwards
        base = add_issue_time_thunder_features(df, th, cap_hours=168)
        th_future_mutated = th.copy()
        th_future_mutated.iloc[m:] = 1.0
        mutated = add_issue_time_thunder_features(df, th_future_mutated, cap_hours=168)

        cols = list(ISSUE_TIME_THUNDER_FEATURES)
        pd.testing.assert_frame_equal(base.loc[: m - 1, cols], mutated.loc[: m - 1, cols])

        # Truncated prefix history matches full history identically
        trunc = add_issue_time_thunder_features(df.iloc[:m].copy(), th.iloc[:m], cap_hours=168)
        pd.testing.assert_frame_equal(base.loc[: m - 1, cols].reset_index(drop=True), trunc[cols].reset_index(drop=True))


class TestUpdatedLeakageGuard:

    def test_permits_4_issue_time_features_by_default_and_blocks_when_disabled(self):
        cols = ["temperature_c", "hour_sin", *ISSUE_TIME_THUNDER_FEATURES]
        assert_no_target_leakage(cols, allow_issue_time_thunder=True)

        with pytest.raises(ValueError, match="thunder_now"):
            assert_no_target_leakage(cols, allow_issue_time_thunder=False)

    @pytest.mark.parametrize("bad_col", [
        "thunder",
        "present_weather",
        "thunder_next_1h",
        "thunder_next_6h",
        "target_1h",
        "target_thunder",
    ])
    def test_still_strictly_blocks_targets_and_raw_weather_labels(self, bad_col):
        cols = ["temperature_c", *ISSUE_TIME_THUNDER_FEATURES, bad_col]
        with pytest.raises(ValueError, match=bad_col):
            assert_no_target_leakage(cols, allow_issue_time_thunder=True)


class TestV2ReportArtifacts:

    def test_v2_vs_v1_comparison_integrity_if_present(self):
        comp_path = REPORTS / "v2_vs_v1_comparison.json"
        if not comp_path.exists():
            pytest.skip("v2_vs_v1_comparison.json not generated yet")

        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        assert comp["v1_n_features"] == 46
        assert comp["v2_n_features"] == 50
        assert comp["test_split"]["n_rows"] == 12224
        assert comp["test_split"]["n_positive_hours"] == 199
        assert comp["test_split"]["n_true_storm_events"] == 67

        m3 = json.loads((REPORTS / "model_comparison_metrics.json").read_text(encoding="utf-8"))
        assert m3["n_features"] == 50
        for ft in ISSUE_TIME_THUNDER_FEATURES:
            assert ft in m3["features"]
        assert all("visibility" not in f.lower() for f in m3["features"])
