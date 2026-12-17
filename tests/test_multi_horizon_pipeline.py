"""Unit checks for the experimental multi-horizon training workflow."""
import numpy as np
import pandas as pd

from scripts.train_multi_horizon import select_f1_threshold
from thunderstorm.future.targets import make_horizon_target


def test_validation_threshold_is_finite_and_selects_positive_predictions():
    y = np.array([0, 0, 1, 1], dtype=int)
    p = np.array([0.05, 0.20, 0.70, 0.90], dtype=float)
    threshold = select_f1_threshold(y, p)
    assert 0.0 <= threshold <= 1.0
    assert ((p >= threshold).astype(int) == y).all()


def test_multi_horizon_targets_are_distinct_and_future_only():
    idx = pd.date_range("2025-06-01", periods=10, freq="h")
    event = pd.Series([0, 0, 0, 1, 0, 0, 0, 0, 0, 0], index=idx, name="thunder")
    y1 = make_horizon_target(event, 1)
    y3 = make_horizon_target(event, 3)
    y6 = make_horizon_target(event, 6)

    # A storm at t+3 is not positive for the 1-hour target, but is positive
    # for the 3-hour and 6-hour target at origin t.
    assert y1.loc[idx[0]] == 0
    assert y3.loc[idx[0]] == 1
    assert y6.loc[idx[0]] == 1
    assert y1.loc[idx[2]] == 1
