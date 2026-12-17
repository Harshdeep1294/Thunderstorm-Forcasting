"""Future target information must not enter the feature set (synthetic TEST FIXTURES only)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic_fixtures import fixture_event_series, fixture_frame  # noqa: E402
from thunderstorm.future.features import (  # noqa: E402
    add_cyclical_time_features, add_lag_and_trend_features, assert_no_target_leakage)
from thunderstorm.future.targets import build_all_targets, make_horizon_target  # noqa: E402

COLS = ["pressure_hpa", "temperature_c"]


def test_lag_features_use_only_past_values():
    df = fixture_frame(48)
    out = add_lag_and_trend_features(df, COLS, lags=(1, 3))
    # value k rows earlier, never later
    assert out["temperature_c_lag3h"].iloc[10] == df["temperature_c"].iloc[7]
    assert out["pressure_hpa_lag1h"].iloc[10] == df["pressure_hpa"].iloc[9]
    assert out["temperature_c_lag3h"].iloc[:3].isna().all()      # nothing before the start


def test_features_at_time_t_do_not_change_when_the_future_changes():
    df = fixture_frame(60)
    m = 30                                                       # forecast origin = row 29
    base = add_cyclical_time_features(add_lag_and_trend_features(df, COLS))
    altered = df.copy()
    altered.loc[altered.index >= m, COLS] = 99999.0              # overwrite everything AFTER the origin
    new = add_cyclical_time_features(add_lag_and_trend_features(altered, COLS))
    feature_cols = [c for c in base.columns if c != "timestamp"]
    pd.testing.assert_frame_equal(base.loc[: m - 1, feature_cols], new.loc[: m - 1, feature_cols])


def test_features_computed_on_truncated_history_equal_features_on_full_history():
    df = fixture_frame(60)
    full = add_lag_and_trend_features(df, COLS)
    trunc = add_lag_and_trend_features(df.iloc[:35].copy(), COLS)
    pd.testing.assert_frame_equal(full.iloc[:35].reset_index(drop=True), trunc.reset_index(drop=True))


def test_cyclical_time_features_depend_only_on_the_timestamp():
    df = fixture_frame(48)
    a = add_cyclical_time_features(df)
    b = add_cyclical_time_features(df.assign(temperature_c=-1.0, pressure_hpa=-1.0))
    for c in ("hour_sin", "hour_cos", "month_sin", "month_cos"):
        assert a[c].tolist() == b[c].tolist()


def test_target_does_look_into_the_future_so_it_must_never_be_a_feature():
    ev = fixture_event_series(12, event_positions=[6])
    y = make_horizon_target(ev, 3)
    assert y.iloc[3] == 1.0 and y.iloc[5] == 1.0                 # rows 3..5 see the event at row 6
    assert y.iloc[2] == 0.0 and y.iloc[6] == 0.0                 # row 2 window = rows 3-5; row 6 window = rows 7-9
    ev2 = ev.copy(); ev2.iloc[6] = 0.0                           # remove the future event ...
    assert make_horizon_target(ev2, 3).iloc[3] == 0.0            # ... and the target at row 3 changes


def test_guard_rejects_target_columns_in_feature_list():
    ok = ["pressure_hpa", "pressure_hpa_lag1h", "pressure_hpa_chg3h", "hour_sin"]
    assert_no_target_leakage(ok)                                  # passes silently
    for bad in ("thunder_next_1h", "thunder_next_6h"):
        try:
            assert_no_target_leakage(ok + [bad])
        except ValueError as exc:
            assert bad in str(exc)
        else:
            raise AssertionError(f"{bad} should have been rejected")
    try:
        assert_no_target_leakage(["x", "my_label"], target_columns=["my_label"])
    except ValueError:
        pass
    else:
        raise AssertionError("explicit target column should have been rejected")


def test_feature_functions_never_create_target_named_columns():
    df = fixture_frame(48)
    feats = add_cyclical_time_features(add_lag_and_trend_features(df, COLS))
    assert_no_target_leakage(list(feats.columns))                 # no 'thunder_next_*' produced
    targets = build_all_targets(fixture_event_series(48, event_positions=[20]))
    assert set(targets.columns) == {"thunder_next_1h", "thunder_next_3h", "thunder_next_6h"}
    joined = feats.set_index("timestamp").join(targets)
    feature_only = [c for c in joined.columns if c not in targets.columns]
    assert_no_target_leakage(feature_only, target_columns=targets.columns)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
