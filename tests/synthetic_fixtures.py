"""TEST FIXTURES ONLY - synthetic data for unit tests.

*** Everything in this file is invented for testing code. It is NOT research data,
*** NOT a sample of the real Ahmedabad record, and must never be used for results
*** or figures. Values follow simple arithmetic patterns so that tests are
*** deterministic and easy to read.
"""
import pandas as pd

FIXTURE_LABEL = "TEST FIXTURE - synthetic, not research data"


def hourly_index(n: int, start: str = "2024-01-01 00:00") -> pd.DatetimeIndex:
    """n consecutive hourly timestamps (synthetic)."""
    return pd.date_range(start, periods=n, freq="h")


def fixture_frame(n: int = 500, start: str = "2024-01-01 00:00") -> pd.DataFrame:
    """Synthetic hourly frame: 'timestamp' column plus two simple numeric columns."""
    idx = hourly_index(n, start)
    return pd.DataFrame({
        "timestamp": idx,
        "pressure_hpa": [1000.0 + (i % 24) * 0.5 for i in range(n)],   # repeating pattern
        "temperature_c": [25.0 + i * 0.1 for i in range(n)],            # steadily rising
    })


def fixture_event_series(n: int, event_positions=(), unobserved_positions=(), start: str = "2024-01-01 00:00") -> pd.Series:
    """Synthetic 0/1 event series on an hourly index; NaN at 'unobserved_positions'."""
    ev = pd.Series(0.0, index=hourly_index(n, start))
    for p in event_positions:
        ev.iloc[p] = 1.0
    for p in unobserved_positions:
        ev.iloc[p] = float("nan")
    return ev


def fixture_weather_frame(n: int, thunder_positions=(), missing_positions=(), start: str = "2024-01-01 00:00") -> pd.DataFrame:
    """Synthetic frame shaped like the project's hourly CSV (timestamp + present_weather text).

    Rows at 'missing_positions' are removed to mimic hours with no observation.
    """
    idx = hourly_index(n, start)
    pw = pd.array([pd.NA] * n, dtype="string")
    for p in thunder_positions:
        pw[p] = "TS:95"
    df = pd.DataFrame({"timestamp": idx, "temperature_c": 30.0, "present_weather": pw})
    return df.drop(index=list(missing_positions)).reset_index(drop=True)
