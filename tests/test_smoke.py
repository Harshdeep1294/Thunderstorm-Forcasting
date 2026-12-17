"""Quick self-check: python tests/test_smoke.py   (no extra libraries needed)"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from thunderstorm import analysis, quality  # noqa: E402
from thunderstorm.data_loader import load_weather_csv  # noqa: E402
from thunderstorm.future.targets import make_horizon_target  # noqa: E402


def test_target_logic():
    idx = pd.date_range("2024-01-01", periods=8, freq="h")
    ev = pd.Series([0, 0, 1, 0, 0, 0, 0, 0], index=idx, dtype=float)
    got = make_horizon_target(ev, 3).tolist()
    assert got[:2] == [1.0, 1.0] and got[2:5] == [0.0, 0.0, 0.0] and pd.isna(got[5:]).all()
    ev2 = ev.copy(); ev2.iloc[3] = float("nan")          # unobserved hour in the window
    assert pd.isna(make_horizon_target(ev2, 3).iloc[2])  # cannot be sure -> NaN, not 0


def test_real_data():
    # Prefer the PSV-only processed dataset; fall back to the original raw CSV.
    psv_file = ROOT / "data" / "processed" / "ghcnh_psv_2020_2026_hourly.csv"
    raw_file  = ROOT / "data" / "raw" / "ahmedabad_vaah_ghcnh_hourly.csv"
    f = psv_file if psv_file.exists() else (raw_file if raw_file.exists() else None)
    if f is None:
        print("skip: no real data file found"); return
    df, _ = load_weather_csv(f)
    assert quality.duplicate_report(df)["duplicate_timestamps"] == 0
    assert analysis.thunder_candidate_flag(df).sum() > 0


if __name__ == "__main__":
    test_target_logic(); test_real_data(); print("All smoke tests passed")
