"""Handling of missing (unobserved) target information (synthetic TEST FIXTURES only)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic_fixtures import fixture_event_series, fixture_weather_frame  # noqa: E402
from thunderstorm.analysis import label_readiness  # noqa: E402
from thunderstorm.future.targets import make_horizon_target  # noqa: E402


def test_all_hours_observed_and_no_event_gives_zero_not_nan():
    y = make_horizon_target(fixture_event_series(10), 3)
    assert y.iloc[:7].tolist() == [0.0] * 7           # full windows, all observed
    assert y.iloc[7:].isna().all()                    # last 3 rows have no complete window


def test_unobserved_hour_in_window_without_event_gives_nan_never_zero():
    ev = fixture_event_series(10, unobserved_positions=[5])
    y = make_horizon_target(ev, 3)
    for t in (2, 3, 4):                               # windows t+1..t+3 contain row 5
        assert pd.isna(y.iloc[t]), f"row {t} must be NaN, not 0"
    assert y.iloc[0] == 0.0 and y.iloc[1] == 0.0      # windows rows 1-3 / 2-4 fully observed
    assert y.iloc[5] == 0.0                           # row 5's own value is irrelevant to its target


def test_observed_event_wins_over_unobserved_hours_in_same_window():
    ev = fixture_event_series(10, event_positions=[4], unobserved_positions=[5])
    y = make_horizon_target(ev, 3)
    assert y.iloc[2] == 1.0 and y.iloc[3] == 1.0      # the event is certain even though row 5 is unknown


def test_missing_value_at_the_forecast_hour_itself_does_not_change_its_target():
    a = fixture_event_series(10, event_positions=[6])
    b = fixture_event_series(10, event_positions=[6], unobserved_positions=[3])
    assert make_horizon_target(a, 2).iloc[3] == make_horizon_target(b, 2).iloc[3]   # both: window rows 4-5 -> 0.0
    assert make_horizon_target(a, 3).iloc[3] == make_horizon_target(b, 3).iloc[3] == 1.0


def test_truncated_final_window_is_nan_unless_an_event_is_already_seen():
    ev = fixture_event_series(8, event_positions=[7])
    y = make_horizon_target(ev, 3)
    assert y.iloc[4] == 1.0 and y.iloc[6] == 1.0      # partial window but the event is already observed
    assert pd.isna(y.iloc[7])                         # nothing after the last row
    y0 = make_horizon_target(fixture_event_series(8), 3)
    assert y0.iloc[5:].isna().all()                   # partial window, no event seen -> unknown


def test_entirely_unobserved_series_is_entirely_nan():
    ev = fixture_event_series(6, unobserved_positions=range(6))
    assert make_horizon_target(ev, 2).isna().all()


def test_label_readiness_counts_only_labelled_hours():
    # 30 rows; thunder at row 10; rows 18-21 removed (no observation at all)
    df = fixture_weather_frame(30, thunder_positions=[10], missing_positions=[18, 19, 20, 21])
    out = label_readiness(df, horizons=(1, 3))
    for h in (1, 3):
        assert out.loc[h, "positive_hours"] <= out.loc[h, "labelled_hours"]
        assert out.loc[h, "labelled_hours"] < 30                    # unlabelled (NaN) hours are excluded
    assert out.loc[1, "positive_hours"] == 1                         # only row 9 sees the event at row 10
    assert out.loc[3, "positive_hours"] == 3                         # rows 7, 8, 9


def test_dropping_nan_targets_before_training_leaves_no_nan():
    ev = fixture_event_series(40, event_positions=[10, 30], unobserved_positions=[20, 21])
    y = make_horizon_target(ev, 3)
    assert y.isna().any()
    clean = y.dropna()
    assert clean.notna().all() and set(clean.unique()) <= {0.0, 1.0}


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
