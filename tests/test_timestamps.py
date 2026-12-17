"""Duplicate and irregular timestamps (synthetic TEST FIXTURES only; tiny in-memory CSVs)."""
import io
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic_fixtures import fixture_event_series, fixture_frame  # noqa: E402
from thunderstorm import analysis, quality  # noqa: E402
from thunderstorm.data_loader import load_weather_csv  # noqa: E402
from thunderstorm.future.features import add_lag_and_trend_features, assert_regular_hourly_index  # noqa: E402
from thunderstorm.future.targets import make_horizon_target  # noqa: E402


def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


# ---------------------------------------------------------------- loader / quality
def test_loader_sorts_rows_and_keeps_duplicates_but_reports_them():
    csv = io.StringIO(
        "timestamp,temperature_c\n"
        "2024-01-01 02:00,30\n2024-01-01 00:00,28\n2024-01-01 01:00,29\n2024-01-01 01:00,29.5\n")
    df, info = load_weather_csv(csv)
    assert df["timestamp"].is_monotonic_increasing                 # sorted
    assert len(df) == 4                                            # duplicate kept, nothing silently dropped
    assert quality.duplicate_report(df)["duplicate_timestamps"] == 1


def test_loader_drops_and_counts_unparseable_timestamps():
    csv = io.StringIO("timestamp,temperature_c\n2024-01-01 00:00,28\nnot-a-date,29\n2024-01-01 02:00,30\n")
    df, info = load_weather_csv(csv)
    assert len(df) == 2 and info["unparseable_timestamps"] == 1


def test_interval_report_finds_irregular_spacing_and_gaps():
    ts = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 02:00",
                         "2024-01-01 05:00", "2024-01-01 06:00", "2024-01-01 06:00"])   # 3-h gap + duplicate
    rep = quality.interval_report(pd.DataFrame({"timestamp": ts}))
    assert rep["expected_step"] == pd.Timedelta(hours=1)
    assert len(rep["gaps"]) == 1 and int(rep["gaps"]["missing_steps"].iloc[0]) == 2
    assert rep["missing_steps_total"] == 2


# ---------------------------------------------------------------- hourly grid
def test_hourly_regular_merges_subhour_and_duplicate_rows_and_marks_missing_hours():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-01-01 00:10", "2024-01-01 00:50", "2024-01-01 00:50", "2024-01-01 03:00"]),
        "temperature_c": [30.0, 32.0, 32.0, 31.0],
        "present_weather": pd.array([pd.NA, "TS:95", "TS:95", pd.NA], dtype="string")})
    h = analysis.hourly_regular(df)
    assert h.index.is_unique and h.index.freq is not None
    assert h.index.tolist() == list(pd.date_range("2024-01-01 00:00", "2024-01-01 03:00", freq="h"))
    assert h.loc["2024-01-01 00:00", "thunder"] == 1.0               # any report in the hour -> 1
    assert h.loc["2024-01-01 00:00", "temperature_c"] == (30.0 + 32.0 + 32.0) / 3
    assert h["thunder"].iloc[1:3].isna().all()                        # no observation -> unknown, not 0
    assert h.loc["2024-01-01 03:00", "thunder"] == 0.0


def test_supported_path_hourly_regular_then_target_keeps_an_event_at_30_minutes_past():
    df = pd.DataFrame({
        "timestamp": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 01:30", "2024-01-01 02:00"]),
        "temperature_c": 30.0,
        "present_weather": pd.array([pd.NA, "TS:95", pd.NA], dtype="string")})
    h = analysis.hourly_regular(df)                                   # floors 01:30 into the 01:00 hour
    y = make_horizon_target(h["thunder"], 1)
    assert y.loc["2024-01-01 00:00"] == 1.0


# ---------------------------------------------------------------- make_horizon_target input rules
def test_target_rejects_duplicate_timestamps():
    idx = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 01:00", "2024-01-01 01:00", "2024-01-01 02:00"])
    assert _raises(lambda: make_horizon_target(pd.Series([0, 1, 0, 0], index=idx, dtype=float), 1))


def test_target_rejects_non_datetime_index():
    assert _raises(lambda: make_horizon_target(pd.Series([0.0, 1.0, 0.0]), 1))


def test_target_is_independent_of_input_row_order():
    ev = fixture_event_series(8, event_positions=[5])
    shuffled = ev.iloc[[3, 0, 7, 2, 5, 1, 6, 4]]
    a, b = make_horizon_target(ev, 2), make_horizon_target(shuffled, 2)
    assert a.index.equals(b.index) and a.equals(b)


def test_known_limitation_off_hour_row_passed_directly_to_target_is_silently_dropped():
    """KNOWN LIMITATION (documented, not endorsed): make_horizon_target expects hour-aligned input.
    An event stamped 00:30 is NOT seen if the series is passed in directly (asfreq('h') drops it),
    so the target is 0.0 instead of 1.0. The supported path floors timestamps first
    (analysis.hourly_regular) - see the previous test."""
    idx = pd.DatetimeIndex(["2024-01-01 00:00", "2024-01-01 00:30", "2024-01-01 01:00"])
    y = make_horizon_target(pd.Series([0.0, 1.0, 0.0], index=idx), 1)
    assert y.loc["2024-01-01 00:00"] == 0.0 and len(y) == 2


# ---------------------------------------------------------------- guards and row-based lags
def test_regular_index_guard_accepts_a_clean_grid_and_rejects_bad_ones():
    good = fixture_frame(10)
    assert_regular_hourly_index(good, "timestamp")                    # no exception
    assert_regular_hourly_index(good.set_index("timestamp"))          # works on an index too
    dup = pd.concat([good, good.iloc[[3]]], ignore_index=True)
    assert _raises(lambda: assert_regular_hourly_index(dup, "timestamp"))
    unsorted = good.iloc[[1, 0, 2, 3, 4, 5, 6, 7, 8, 9]]
    assert _raises(lambda: assert_regular_hourly_index(unsorted, "timestamp"))
    off = good.copy(); off.loc[4, "timestamp"] += pd.Timedelta(minutes=30)
    assert _raises(lambda: assert_regular_hourly_index(off, "timestamp"))
    gap = good.drop(index=[4]).reset_index(drop=True)
    assert _raises(lambda: assert_regular_hourly_index(gap, "timestamp"))


def test_lag_features_are_time_correct_on_a_regular_grid_with_missing_hour_rows():
    df = fixture_frame(10)
    df.loc[4, ["temperature_c", "pressure_hpa"]] = float("nan")       # hour 4 unobserved but its ROW exists
    out = add_lag_and_trend_features(df, ["temperature_c"], lags=(1,))
    assert pd.isna(out["temperature_c_lag1h"].iloc[5])                # lag of hour 5 is hour 4 -> NaN
    assert out["temperature_c_lag1h"].iloc[6] == df["temperature_c"].iloc[5]


def test_known_limitation_lag_features_are_row_based_on_an_irregular_frame():
    """KNOWN LIMITATION (documented, not endorsed): if hour rows are simply missing (not NaN rows),
    'lag1h' is the previous ROW, which can be several hours earlier. Always build lags from
    analysis.hourly_regular output and call assert_regular_hourly_index first."""
    df = fixture_frame(10).drop(index=[4, 5]).reset_index(drop=True)  # hours 4 and 5 removed
    out = add_lag_and_trend_features(df, ["temperature_c"], lags=(1,))
    t_after_gap = out.loc[out["timestamp"] == pd.Timestamp("2024-01-01 06:00")].iloc[0]
    assert t_after_gap["temperature_c_lag1h"] == fixture_frame(10)["temperature_c"].iloc[3]   # value from 3 h earlier


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
