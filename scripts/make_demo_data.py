"""Create a SYNTHETIC demo CSV so you can test the project without internet.

!!! THIS IS FAKE DATA - it is NOT real Ahmedabad weather. !!!
Every row carries data_source = 'SYNTHETIC_DEMO' and the dashboard/report show a warning.
Never present results from this file as research findings.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thunderstorm.config import DATA_RAW  # noqa: E402


def make(days=365, seed=42):
    rng = np.random.default_rng(seed)
    t = pd.date_range("2023-01-01", periods=days * 24, freq="h")
    doy, hr = t.dayofyear.values, t.hour.values
    temp = 27 + 7 * np.sin((doy - 100) / 365 * 2 * np.pi) + 5 * np.sin((hr - 9) / 24 * 2 * np.pi) + rng.normal(0, 1, len(t))
    hum = np.clip(55 + 25 * np.sin((doy - 170) / 365 * 2 * np.pi) - 2 * (temp - 27) + rng.normal(0, 6, len(t)), 5, 100)
    dew = temp - (100 - hum) / 5
    rain = np.where(rng.random(len(t)) < 0.04 * (hum / 60), rng.exponential(2, len(t)), 0.0)
    code = np.where(rain > 0, rng.choice([61, 63, 80, 95], len(t), p=[.4, .3, .2, .1]),
                    rng.choice([0, 1, 2, 3], len(t), p=[.4, .3, .2, .1]))
    df = pd.DataFrame({
        "time": t, "temperature_2m": temp.round(1), "dew_point_2m": dew.round(1),
        "relative_humidity_2m": hum.round(0), "pressure_msl": (1008 + rng.normal(0, 3, len(t))).round(1),
        "wind_speed_10m": np.abs(rng.normal(10, 5, len(t))).round(1),
        "wind_direction_10m": rng.integers(0, 360, len(t)), "precipitation": rain.round(1),
        "visibility": rng.normal(8000, 1500, len(t)).clip(500, 20000).round(0), "weather_code": code,
    })
    # inject imperfections so the quality checks have something to find
    df.loc[rng.choice(len(df), 300, replace=False), "visibility"] = np.nan
    df.loc[rng.choice(len(df), 80, replace=False), "pressure_msl"] = np.nan
    df = df.drop(index=range(2000, 2030)).reset_index(drop=True)      # a 30-hour gap
    df = pd.concat([df, df.iloc[[10, 11, 12]]], ignore_index=True)    # duplicated rows
    df["data_source"] = "SYNTHETIC_DEMO"
    return df


if __name__ == "__main__":
    out = DATA_RAW / "SYNTHETIC_DEMO_ahmedabad.csv"
    make().to_csv(out, index=False)
    print(f"Wrote SYNTHETIC demo file: {out}\nREMINDER: this is fake data, for testing only.")
