"""Helper utilities for the Streamlit 'Predict' tab.

Kept separate from Streamlit UI widgets so all four input modes, range/schema
builders, plain-language alert labels, and optional live fetch parsing can be
unit-tested directly with pytest.
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from thunderstorm.analysis import thunder_candidate_flag  # noqa: E402
from thunderstorm.config import IEM_STATION, TIMESTAMP   # noqa: E402
from thunderstorm.future.predict import REQUIRED_MET_COLS  # noqa: E402

IEM_ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
IEM_FIELDS = ["tmpf", "dwpf", "relh", "drct", "sknt", "gust", "p01i", "mslp", "vsby", "wxcodes"]


def build_dataset_history_window(
    df: pd.DataFrame,
    issue_ts: pd.Timestamp | str,
    lookback_hours: int = 192,
) -> tuple[pd.DataFrame, dict]:
    """Slice ``[issue_ts - lookback_hours, issue_ts]`` plus actual t+1h outcome.

    The returned ``actual_outcome`` is strictly for post-hoc display after
    ``predict_next_hour`` runs and is never passed into inference.
    """
    issue_hour = pd.Timestamp(issue_ts).floor("h")
    ts_col = pd.to_datetime(df[TIMESTAMP])
    mask = (ts_col >= issue_hour - pd.Timedelta(hours=lookback_hours)) & (ts_col.dt.floor("h") <= issue_hour)
    window_df = df.loc[mask].copy()

    target_hour = issue_hour + pd.Timedelta(hours=1)
    next_rows = df.loc[ts_col.dt.floor("h") == target_hour].copy()
    if next_rows.empty:
        actual = {
            "observed": False,
            "target_hour": str(target_hour),
            "thunder": None,
            "present_weather": "(unobserved / outside dataset)",
        }
    else:
        th_val = int(thunder_candidate_flag(next_rows).max())
        pw_vals = [
            str(v).strip()
            for v in next_rows.get("present_weather", pd.Series(dtype=str)).dropna().unique()
            if str(v).strip()
        ]
        actual = {
            "observed": True,
            "target_hour": str(target_hour),
            "thunder": th_val,
            "present_weather": " | ".join(pw_vals) if pw_vals else "(none reported)",
        }
    return window_df, actual


def build_manual_history_df(
    issue_ts: pd.Timestamp | str,
    anchors: dict[int, dict[str, float]],
    *,
    thunder_now: bool,
    thunder_lag1h: bool = False,
    thunder_lag3h: bool = False,
) -> pd.DataFrame:
    """Structure user-entered anchor points (offsets 0, 1, 3, 6 h) cleanly.

    Unentered intermediate hours (offsets 2, 4, 5 h) remain ``NaN`` rather than
    being pretended as observed values.  Required anchors (0, 1, 3, 6 h) carry
    the exact user inputs, and ``thunder`` at intermediate hours (2, 4, 5, 6 h)
    stays ``NaN`` unless entered.
    """
    issue_hour = pd.Timestamp(issue_ts).floor("h")
    rows = []
    for offset_h in (6, 5, 4, 3, 2, 1, 0):
        ts = issue_hour - pd.Timedelta(hours=offset_h)
        row: dict[str, object] = {TIMESTAMP: ts}
        anchor = anchors.get(offset_h)
        for col in REQUIRED_MET_COLS:
            row[col] = float(anchor[col]) if (anchor is not None and col in anchor) else np.nan
        if offset_h == 0:
            row["thunder"] = 1.0 if thunder_now else 0.0
        elif offset_h == 1:
            row["thunder"] = 1.0 if thunder_lag1h else 0.0
        elif offset_h == 3:
            row["thunder"] = 1.0 if thunder_lag3h else 0.0
        else:
            row["thunder"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def sample_prediction_template_csv() -> str:
    """Return a clean 7-row CSV template compatible with uploaded inference."""
    ts = pd.date_range("2025-05-05 14:00", periods=7, freq="h")
    sample = pd.DataFrame({
        "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "temperature_c": [38.0, 38.5, 38.0, 37.0, 35.5, 34.0, 30.0],
        "dew_point_c":   [21.0, 21.5, 22.0, 22.5, 23.0, 23.5, 24.0],
        "humidity_pct":  [37.0, 38.0, 40.0, 43.0, 48.0, 54.0, 70.0],
        "pressure_hpa":  [1004.0, 1003.5, 1003.0, 1002.5, 1002.0, 1002.5, 1003.5],
        "wind_speed_kmh":[12.0, 14.0, 15.0, 18.0, 22.0, 28.0, 42.0],
        "wind_direction_deg": [210.0, 215.0, 220.0, 230.0, 240.0, 250.0, 260.0],
        "present_weather": ["", "", "", "", "", "HZ:05", "TS:95"],
    })
    return sample.to_csv(index=False)


def plain_language_alert_level(prob: float, thresholds: dict[str, float]) -> str:
    """Return a plain-language alert band from model probability and val thresholds."""
    t_high = float(thresholds.get("max_f1", 0.5))
    t_low = float(thresholds.get("recall_ge70", 0.1))
    lo_cut = min(t_low, t_high)
    hi_cut = max(t_low, t_high)
    if prob >= hi_cut:
        return "Elevated (exceeds balanced max_f1 threshold)"
    if prob >= lo_cut:
        return "Watch / Screening (exceeds high-recall threshold)"
    return "Low (below validation alert thresholds)"


def parse_iem_asos_response(csv_text: str, station: str = IEM_STATION) -> pd.DataFrame:
    """Parse raw IEM ASOS CSV text into standard hourly weather rows."""
    raw = pd.read_csv(io.StringIO(csv_text), na_values=["M", ""], low_memory=False)
    if raw.empty or "valid" not in raw.columns:
        raise RuntimeError(f"IEM returned no usable rows for station {station}.")

    raw["valid"] = pd.to_datetime(raw["valid"], errors="coerce")
    for c in IEM_FIELDS[:-1]:
        raw[c] = pd.to_numeric(raw[c].replace("T", 0.0), errors="coerce")
    raw = raw.dropna(subset=["valid"])
    if raw.empty:
        raise RuntimeError("No valid timestamps in IEM response.")

    raw["hour"] = raw["valid"].dt.floor("h")
    g = raw.groupby("hour")
    out = pd.DataFrame({
        "timestamp": g["valid"].min().dt.floor("h"),
        "temperature_c": ((g["tmpf"].mean() - 32.0) * 5.0 / 9.0).round(2),
        "dew_point_c": ((g["dwpf"].mean() - 32.0) * 5.0 / 9.0).round(2),
        "humidity_pct": g["relh"].mean().round(1),
        "pressure_hpa": g["mslp"].mean().round(1),
        "wind_speed_kmh": (g["sknt"].mean() * 1.852).round(1),
        "wind_direction_deg": g["drct"].mean().round(0),
        "present_weather": g["wxcodes"].agg(
            lambda x: " ".join(sorted({str(v) for v in x.dropna() if str(v).strip()}))
        ),
    }).reset_index(drop=True)
    out["data_source"] = f"IEM ASOS/METAR station {station} (live fetch, IST)"
    return out



def parse_open_meteo_forecast_response(payload: dict) -> pd.DataFrame:
    """Convert Open-Meteo hourly forecast JSON to the model's standard schema.

    These are gridded numerical-weather-model values, not airport observations.
    They are therefore an experimental alternative input source and should not
    be mixed into the NOAA/METAR training dataset without a separate evaluation.
    """
    hourly = payload.get("hourly", {}) if isinstance(payload, dict) else {}
    if not hourly or "time" not in hourly:
        raise RuntimeError("Open-Meteo returned no hourly forecast data.")

    out = pd.DataFrame({
        "timestamp": pd.to_datetime(hourly["time"], errors="coerce"),
        "temperature_c": hourly.get("temperature_2m"),
        "dew_point_c": hourly.get("dew_point_2m"),
        "humidity_pct": hourly.get("relative_humidity_2m"),
        "pressure_hpa": hourly.get("pressure_msl"),
        "wind_speed_kmh": hourly.get("wind_speed_10m"),
        "wind_direction_deg": hourly.get("wind_direction_10m"),
        "weather_code": hourly.get("weather_code"),
    })
    if out["timestamp"].isna().any():
        raise RuntimeError("Open-Meteo returned invalid hourly timestamps.")
    required = list(REQUIRED_MET_COLS)
    missing = [c for c in required if c not in out or out[c].isna().all()]
    if missing:
        raise RuntimeError(f"Open-Meteo response is missing required variables: {missing}.")
    for col in required + ["weather_code"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["data_source"] = "Open-Meteo forecast model (Ahmedabad grid point; not station observations)"
    return out.sort_values("timestamp").reset_index(drop=True)


def fetch_live_open_meteo_window(
    hours_back: int = 192,
    timeout: int = 30,
) -> pd.DataFrame:
    """Fetch recent hourly Open-Meteo forecast-model values for experimental inference."""
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError("The 'requests' library is required for Open-Meteo fetch.") from exc

    from thunderstorm.config import LATITUDE, LONGITUDE

    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "hourly": ",".join([
            "temperature_2m", "dew_point_2m", "relative_humidity_2m",
            "pressure_msl", "wind_speed_10m", "wind_direction_10m", "weather_code",
        ]),
        "past_days": 7,
        "forecast_days": 1,
        "timezone": "Asia/Kolkata",
    }
    try:
        response = requests.get(OPEN_METEO_FORECAST_URL, params=params, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        raise RuntimeError(f"Open-Meteo forecast feed unavailable: {exc}") from exc

    frame = parse_open_meteo_forecast_response(payload)
    now_ist = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).floor("h")
    frame = frame[frame["timestamp"] <= now_ist].tail(max(int(hours_back), 7)).copy()
    if frame.empty:
        raise RuntimeError("Open-Meteo returned no completed hourly rows at or before the current hour.")
    frame["data_source"] = "Open-Meteo forecast model (Ahmedabad grid point; not station observations)"
    return frame.reset_index(drop=True)

def fetch_live_iem_window(
    hours_back: int = 48,
    station: str = IEM_STATION,
    timeout: int = 20,
) -> pd.DataFrame:
    """Optionally fetch recent hourly METAR observations from IEM (IST).

    Raises a clear RuntimeError on network errors or empty payloads.
    """
    try:
        import requests
    except ImportError as exc:
        raise RuntimeError("The 'requests' library is required for live IEM fetch.") from exc

    now_ist = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
    start_ist = now_ist - pd.Timedelta(hours=hours_back)
    end_ist = now_ist + pd.Timedelta(days=1)

    params = [("station", station)] + [("data", f) for f in IEM_FIELDS] + [
        ("year1", start_ist.year), ("month1", start_ist.month), ("day1", start_ist.day),
        ("year2", end_ist.year), ("month2", end_ist.month), ("day2", end_ist.day),
        ("tz", "Asia/Kolkata"), ("format", "onlycomma"), ("latlon", "no"),
        ("missing", "M"), ("trace", "T"), ("direct", "no"),
        ("report_type", 3), ("report_type", 4),
    ]
    try:
        resp = requests.get(IEM_ASOS_URL, params=params, timeout=timeout)
        resp.raise_for_status()
    except Exception as exc:
        raise RuntimeError(f"Live IEM fetch unavailable: {exc}") from exc

    return parse_iem_asos_response(resp.text, station=station)
