"""Chronological train/validation/test splitting (uses synthetic TEST FIXTURES only).

Run:  python tests/test_split_chronological.py     (or: python tests/run_tests.py)
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic_fixtures import fixture_frame, hourly_index  # noqa: E402
from thunderstorm.future.evaluation import chronological_split  # noqa: E402

GAP = pd.Timedelta(hours=6)  # default gap_hours of chronological_split


def test_train_precedes_validation_precedes_test():
    tr, va, te = chronological_split(fixture_frame(500))
    assert len(tr) and len(va) and len(te)
    assert tr["timestamp"].max() < va["timestamp"].min()
    assert va["timestamp"].max() < te["timestamp"].min()
    assert tr["timestamp"].max() < te["timestamp"].min()


def test_gap_is_respected_between_sets():
    tr, va, te = chronological_split(fixture_frame(500), gap_hours=6)
    assert va["timestamp"].min() >= tr["timestamp"].max() + GAP
    assert te["timestamp"].min() >= va["timestamp"].max() + GAP
    tr2, va2, te2 = chronological_split(fixture_frame(500), gap_hours=24)
    assert va2["timestamp"].min() >= tr2["timestamp"].max() + pd.Timedelta(hours=24)
    assert te2["timestamp"].min() >= va2["timestamp"].max() + pd.Timedelta(hours=24)


def test_input_order_does_not_matter_and_is_never_shuffled():
    df = fixture_frame(500)
    shuffled = df.sample(frac=1, random_state=0)           # fixture rows in random order
    a = chronological_split(df)
    b = chronological_split(shuffled)
    for x, y in zip(a, b):
        assert x["timestamp"].tolist() == y["timestamp"].tolist()
        assert x["timestamp"].is_monotonic_increasing


def test_sets_are_disjoint_and_only_contain_input_rows():
    df = fixture_frame(500)
    tr, va, te = chronological_split(df)
    sets = [set(tr["timestamp"]), set(va["timestamp"]), set(te["timestamp"])]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    assert set().union(*sets) <= set(df["timestamp"])
    assert sum(len(s) for s in sets) <= len(df)             # gap rows are dropped, never duplicated


def test_split_with_a_large_calendar_gap_stays_chronological():
    # Fixture mimicking a missing year: two blocks of hourly rows with a ~1-year hole between them.
    a = fixture_frame(300, "2019-01-01 00:00")
    b = fixture_frame(300, "2021-01-01 00:00")
    df = pd.concat([a, b], ignore_index=True)
    tr, va, te = chronological_split(df)
    assert tr["timestamp"].max() < va["timestamp"].min() < te["timestamp"].min()
    assert va["timestamp"].max() < te["timestamp"].min()


def test_known_limitation_tiny_input_gives_empty_validation_and_test():
    """KNOWN LIMITATION (documented, not endorsed): when the validation slice is shorter than the
    gap, validation becomes empty and test is then silently empty too (no error is raised).
    If chronological_split is later changed to raise ValueError, update this test."""
    tr, va, te = chronological_split(fixture_frame(20))
    assert len(tr) > 0 and len(va) == 0 and len(te) == 0


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
