"""
test_step2_improvements.py — tests for all Step 2 strengthening changes.

Covers (all synthetic fixtures, no real data needed):

A. targets.py
   A1. Rain-safety guard: assert_no_rain_as_target rejects rain column names.
   A2. Rain series passed to make_horizon_target by name is rejected.
   A3. target_summary returns correct counts including unknown rows.
   A4. Unknown rows are NEVER converted to 0 (original core rule, regression guard).
   A5. build_all_targets returns all three horizon columns.

B. features.py
   B1. assert_no_target_leakage now also rejects 'thunder' and 'present_weather'.
   B2. assert_no_target_leakage accepts normal lag/cyclical columns.
   B3. describe_feature_provenance categorises columns correctly.
   B4. add_lag_and_trend_features skips columns not in DataFrame (no crash).
   B5. add_cyclical_time_features works when timestamp is in index (no ts_col).

C. evaluation.py
   C1. calendar_year_split produces disjoint year sets.
   C2. calendar_year_split respects the gap between train/val and val/test.
   C3. calendar_year_split is strictly chronological (train < val < test).
   C4. calendar_year_split uses the documented default year assignments.
   C5. calendar_year_split with custom year lists works correctly.
   C6. split_summary returns a dict with the expected keys and correct counts.
   C7. chronological_split empty-val edge case: test must also be empty (regression guard).
   C8. calendar_year_split: empty val when gap eats all val rows still produces safe result.
"""
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from synthetic_fixtures import fixture_event_series, fixture_frame  # noqa: E402
from thunderstorm.future.targets import (  # noqa: E402
    assert_no_rain_as_target,
    build_all_targets,
    make_horizon_target,
    target_summary,
)
from thunderstorm.future.features import (  # noqa: E402
    add_cyclical_time_features,
    add_lag_and_trend_features,
    assert_no_target_leakage,
    assert_regular_hourly_index,
    describe_feature_provenance,
)
from thunderstorm.future.evaluation import (  # noqa: E402
    calendar_year_split,
    chronological_split,
    split_summary,
)


# ===========================================================================
# A. targets.py
# ===========================================================================

class TestRainSafetyGuard:
    """A1 — assert_no_rain_as_target rejects all known rain column names."""

    @pytest.mark.parametrize("bad_name", [
        "rain", "rainfall", "precipitation", "precipitation_mm",
        "rain_mm", "precip", "precip_mm",
        "RAIN", "Precipitation_mm", "PRECIP",           # case-insensitive
    ])
    def test_rejects_rain_names(self, bad_name):
        with pytest.raises(ValueError, match="Rain"):
            assert_no_rain_as_target(bad_name)

    @pytest.mark.parametrize("ok_name", [
        "thunder", "present_weather", "temperature_c",
        "humidity_pct", "pressure_hpa", "my_event",
    ])
    def test_accepts_non_rain_names(self, ok_name):
        # Must not raise
        assert_no_rain_as_target(ok_name)


class TestRainSeriesRejected:
    """A2 — make_horizon_target rejects a Series whose name is a rain column."""

    def test_named_rain_series_raises(self):
        idx = pd.date_range("2024-01-01", periods=10, freq="h")
        rain_series = pd.Series(0.0, index=idx, name="precipitation_mm")
        with pytest.raises(ValueError, match="Rain"):
            make_horizon_target(rain_series, 1)

    def test_unnamed_series_passes(self):
        """A series with no name (name=None) should not trigger the rain guard."""
        idx = pd.date_range("2024-01-01", periods=10, freq="h")
        s = pd.Series(0.0, index=idx)      # name is None
        # Should not raise — None is not in the rain column name set
        result = make_horizon_target(s, 1)
        assert result is not None


class TestTargetSummary:
    """A3 — target_summary reports the correct counts."""

    def test_counts_match_manual_calculation(self):
        # 10 rows: event at position 3, unobserved at position 7
        ev = fixture_event_series(10, event_positions=[3], unobserved_positions=[7])
        y = make_horizon_target(ev, horizon_h=1)
        s = target_summary(y)

        assert s["total_rows"]    == 10
        assert s["positive_rows"] == int((y == 1).sum())
        assert s["negative_rows"] == int((y == 0).sum())
        assert s["unknown_rows"]  == int(y.isna().sum())
        assert s["labelled_rows"] == s["positive_rows"] + s["negative_rows"]
        # All five categories must add up to total_rows
        assert s["labelled_rows"] + s["unknown_rows"] == s["total_rows"]

    def test_imbalance_ratio_correct(self):
        idx = pd.date_range("2024-01-01", periods=10, freq="h")
        ev = pd.Series([0.0] * 10, index=idx)
        ev.iloc[5] = 1.0
        y = make_horizon_target(ev, 1)
        s = target_summary(y)
        expected = round(s["negative_rows"] / s["positive_rows"], 1)
        assert s["imbalance_neg_pos"] == expected

    def test_entirely_unobserved_gives_all_unknown(self):
        ev = fixture_event_series(5, unobserved_positions=range(5))
        y = make_horizon_target(ev, 1)
        s = target_summary(y)
        assert s["unknown_rows"]  == 5
        assert s["positive_rows"] == 0
        assert s["negative_rows"] == 0
        assert s["labelled_rows"] == 0
        assert s["positive_rate_pct"] is None


class TestUnobservedNeverZero:
    """A4 — regression guard: unobserved hours stay NaN, never become 0."""

    def test_single_unobserved_hour_stays_nan(self):
        ev = fixture_event_series(10, unobserved_positions=[5])
        y = make_horizon_target(ev, 1)
        # Row 4 looks at row 5 (unobserved) — must be NaN
        assert pd.isna(y.iloc[4]), "Row whose window touches an unobserved hour must be NaN"

    def test_unobserved_window_is_not_zero(self):
        ev = fixture_event_series(6, unobserved_positions=[3])
        y = make_horizon_target(ev, 3)
        # Row 0 looks at rows 1-3; row 3 is unobserved → must be NaN
        assert pd.isna(y.iloc[0]), "Target NaN must not be silently converted to 0"


class TestBuildAllTargets:
    """A5 — build_all_targets returns all three horizon columns."""

    def test_returns_all_three_horizons(self):
        ev = fixture_event_series(20, event_positions=[10])
        df = build_all_targets(ev)
        assert set(df.columns) == {"thunder_next_1h", "thunder_next_3h", "thunder_next_6h"}
        assert len(df) == 20


# ===========================================================================
# B. features.py
# ===========================================================================

class TestNoTargetLeakage:
    """B1 & B2 — assert_no_target_leakage rejects label-source columns."""

    def test_rejects_thunder_column(self):
        """'thunder' is the hourly_regular() flag — it's the label source."""
        with pytest.raises(ValueError, match="thunder"):
            assert_no_target_leakage(["temperature_c", "thunder"])

    def test_rejects_present_weather_column(self):
        """'present_weather' is the raw string the flag comes from."""
        with pytest.raises(ValueError, match="present_weather"):
            assert_no_target_leakage(["humidity_pct", "present_weather"])

    def test_rejects_thunder_next_prefix(self):
        with pytest.raises(ValueError):
            assert_no_target_leakage(["temperature_c", "thunder_next_1h"])

    def test_accepts_normal_feature_columns(self):
        ok_cols = [
            "temperature_c", "dew_point_c", "humidity_pct",
            "pressure_hpa", "wind_speed_kmh",
            "temperature_c_lag1h", "pressure_hpa_chg3h",
            "hour_sin", "hour_cos", "month_sin", "month_cos",
        ]
        # Must not raise
        assert_no_target_leakage(ok_cols)

    def test_rejects_explicit_target_column(self):
        with pytest.raises(ValueError):
            assert_no_target_leakage(["temperature_c", "my_target"], target_columns=["my_target"])


class TestDescribeFeatureProvenance:
    """B3 — describe_feature_provenance correctly categorises columns."""

    def test_categorises_all_groups(self):
        cols = [
            "temperature_c",           # base
            "pressure_hpa_lag3h",      # lag
            "humidity_pct_chg1h",      # change
            "hour_sin",                # cyclical
            "month_cos",               # cyclical
        ]
        prov = describe_feature_provenance(cols)
        assert "temperature_c"       in prov["base"]
        assert "pressure_hpa_lag3h"  in prov["lag"]
        assert "humidity_pct_chg1h"  in prov["change"]
        assert "hour_sin"            in prov["cyclical"]
        assert "month_cos"           in prov["cyclical"]
        assert prov["total"] == 5
        assert "note" in prov   # documentation string is present


class TestAddLagFeaturesMissingColumn:
    """B4 — add_lag_and_trend_features skips columns that are not in the DataFrame."""

    def test_missing_col_does_not_crash(self):
        df = fixture_frame(10)
        # "nonexistent_col" is not in df; function should skip it silently
        result = add_lag_and_trend_features(df, ["pressure_hpa", "nonexistent_col"], lags=(1,))
        assert "pressure_hpa_lag1h" in result.columns
        assert "nonexistent_col_lag1h" not in result.columns


class TestCyclicalFeaturesIndexPath:
    """B5 — add_cyclical_time_features works when timestamp is in index."""

    def test_cyclical_from_index(self):
        df = fixture_frame(24).set_index("timestamp")
        # Pass ts_col pointing to a non-existent column; function falls back to index
        result = add_cyclical_time_features(df, ts_col="timestamp")
        for col in ("hour_sin", "hour_cos", "month_sin", "month_cos"):
            assert col in result.columns
        # hour_sin at midnight (hour=0) should be 0.0
        assert abs(result["hour_sin"].iloc[0]) < 1e-10


# ===========================================================================
# C. evaluation.py
# ===========================================================================

def _make_multi_year_frame(start_year=2020, end_year=2026):
    """Synthetic frame spanning multiple calendar years."""
    idx = pd.date_range(
        f"{start_year}-01-01",
        f"{end_year}-12-31 23:00",
        freq="h",
    )
    df = pd.DataFrame({
        "timestamp": idx,
        "value": range(len(idx)),
        "thunder_next_1h": np.random.default_rng(42).choice(
            [0.0, 1.0], size=len(idx), p=[0.99, 0.01]
        ),
    })
    return df


class TestCalendarYearSplit:
    """C1–C5 — calendar_year_split correctness."""

    def setup_method(self):
        self.df = _make_multi_year_frame(2020, 2026)

    def test_disjoint_year_sets(self):
        """C1 — no timestamp appears in more than one split."""
        tr, va, te = calendar_year_split(self.df)
        t_tr = set(tr["timestamp"])
        t_va = set(va["timestamp"])
        t_te = set(te["timestamp"])
        assert not (t_tr & t_va), "Train and val overlap"
        assert not (t_tr & t_te), "Train and test overlap"
        assert not (t_va & t_te), "Val and test overlap"

    def test_gap_respected(self):
        """C2 — val starts at least gap_hours after train ends; test after val."""
        tr, va, te = calendar_year_split(self.df, gap_hours=6)
        gap = pd.Timedelta(hours=6)
        if len(va):
            assert va["timestamp"].min() >= tr["timestamp"].max() + gap
        if len(va) and len(te):
            assert te["timestamp"].min() >= va["timestamp"].max() + gap

    def test_strictly_chronological(self):
        """C3 — train < val < test in time."""
        tr, va, te = calendar_year_split(self.df)
        if len(va):
            assert tr["timestamp"].max() < va["timestamp"].min()
        if len(te):
            assert va["timestamp"].max() < te["timestamp"].min()

    def test_default_year_assignments(self):
        """C4 — default: train 2020-2023, val 2024, test 2025-2026."""
        tr, va, te = calendar_year_split(self.df)
        train_years = set(tr["timestamp"].dt.year.unique())
        val_years   = set(va["timestamp"].dt.year.unique())
        test_years  = set(te["timestamp"].dt.year.unique())
        assert {2020, 2021, 2022, 2023}.issubset(train_years)
        assert 2024 in val_years
        assert {2025, 2026}.issubset(test_years)
        # Test years must not appear in train or val
        assert not test_years & train_years
        assert not test_years & val_years

    def test_custom_year_lists(self):
        """C5 — custom year lists are honoured."""
        tr, va, te = calendar_year_split(
            self.df,
            train_years=[2020, 2021],
            val_years=[2022],
            test_years=[2023, 2024, 2025, 2026],
        )
        assert set(tr["timestamp"].dt.year.unique()) == {2020, 2021}
        assert 2022 in set(va["timestamp"].dt.year.unique())
        assert {2023, 2024, 2025, 2026}.issubset(set(te["timestamp"].dt.year.unique()))


class TestSplitSummary:
    """C6 — split_summary returns the expected structure."""

    def test_summary_keys_and_values(self):
        df = _make_multi_year_frame(2020, 2026)
        tr, va, te = calendar_year_split(df)
        s = split_summary(tr, va, te, ts_col="timestamp", target_col="thunder_next_1h")

        # Must have keys for all three splits
        for prefix in ("train", "val", "test"):
            assert f"{prefix}_rows"      in s
            assert f"{prefix}_positives" in s
            assert f"{prefix}_start"     in s
            assert f"{prefix}_end"       in s

        # Row counts must be positive
        assert s["train_rows"] > 0
        assert s["val_rows"]   > 0
        assert s["test_rows"]  > 0

        # Positive + negative = rows (all labelled in the synthetic frame)
        for prefix in ("train", "val", "test"):
            pos = s[f"{prefix}_positives"]
            neg = s[f"{prefix}_negatives"]
            rows = s[f"{prefix}_rows"]
            assert pos + neg == rows, f"{prefix} pos+neg != rows"


class TestChronologicalSplitEmptyValEdge:
    """C7 — when val becomes empty, test must also be empty (regression guard)."""

    def test_empty_val_means_empty_test(self):
        # 20 rows is too small for the default gap to leave anything in val/test
        tr, va, te = chronological_split(fixture_frame(20))
        assert len(tr) > 0
        assert len(va) == 0
        assert len(te) == 0


class TestCalendarSplitEmptyValEdge:
    """C8 — calendar_year_split handles empty val gracefully."""

    def test_empty_val_does_not_crash(self):
        df = _make_multi_year_frame(2020, 2026)
        # Ask for a val year that doesn't exist → val should be empty
        tr, va, te = calendar_year_split(
            df,
            train_years=[2020, 2021],
            val_years=[1999],          # year not in the data
            test_years=[2022, 2023],
        )
        assert len(va) == 0
        # Test should still have data (gap falls back to end of train)
        assert len(te) > 0


if __name__ == "__main__":
    # Run without pytest: python tests/test_step2_improvements.py
    for name, obj in sorted(globals().items()):
        if isinstance(obj, type) and name.startswith("Test"):
            inst = obj()
            for method_name in sorted(dir(inst)):
                if method_name.startswith("test_"):
                    if hasattr(inst, "setup_method"):
                        inst.setup_method()
                    getattr(inst, method_name)()
                    print(f"ok  {name}::{method_name}")
    print("All Step 2 tests passed.")
