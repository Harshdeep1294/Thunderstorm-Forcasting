"""Convert NOAA GHCNh station files (.psv, one per year) into ONE clean hourly CSV.

What this does (and nothing more):
  * reads only the columns we need (the raw files have 329 columns)
  * converts units: wind m/s -> km/h, visibility km -> m
  * converts time UTC -> IST (UTC+5:30) and groups observations into hourly buckets
  * pressure = altimeter (QNH, hPa); falls back to sea-level pressure where missing
  * builds `present_weather` text from the MW/AW present-weather codes and, when the
    code fields are empty, from the observation part of the METAR text (TEMPO/BECMG
    forecast groups are NOT used, because a forecast is not an observation)
  * treats wind direction 999 (NOAA's 'variable/calm' code) as blank
  * sets physically IMPOSSIBLE values to blank (e.g. 60 °C, humidity > 100 %) and counts them
It never invents or fills in values. Missing stays missing.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .config import VALID_RANGES

IST_OFFSET = pd.Timedelta(hours=5, minutes=30)
WX_COLS = ["pres_wx_MW1", "pres_wx_MW2", "pres_wx_MW3", "pres_wx_AW1", "pres_wx_AW2", "pres_wx_AW3"]
NUM_COLS = ["temperature", "dew_point_temperature", "relative_humidity", "altimeter", "sea_level_pressure",
            "wind_direction", "wind_speed", "wind_gust", "precipitation", "visibility"]
USECOLS = ["STATION", "Station_name", "DATE"] + NUM_COLS + WX_COLS + ["REM"]
_METAR_SPLIT = re.compile(r"\b(?:TEMPO|BECMG|NOSIG|FM\d{4}|PROB\d\d)\b")
_METAR_TS = re.compile(r"(?:^|\s)(?:[-+]|VC)?(?:RE)?(?:SH)?TS(?:RA|GR|GS|SN|PL|DZ)*(?=\s|$)")


class GHCNhError(Exception):
    pass


def read_psv_files(paths) -> pd.DataFrame:
    paths = [Path(p) for p in paths]
    if not paths:
        raise GHCNhError("No .psv files found.")
    frames = []
    for p in sorted(paths):
        try:
            frames.append(pd.read_csv(p, sep="|", usecols=lambda c: c in USECOLS, low_memory=False))
        except Exception as exc:
            raise GHCNhError(f"Could not read {p.name}: {exc}")
    raw = pd.concat(frames, ignore_index=True)
    if "DATE" not in raw.columns:
        raise GHCNhError("These do not look like GHCNh files (no DATE column).")
    return raw


def _obs_wx(raw: pd.DataFrame) -> pd.Series:
    """Per-observation present-weather text, e.g. 'HZ:05 TS:95'."""
    codes = raw[[c for c in WX_COLS if c in raw.columns]].fillna("").astype(str)
    rem = raw["REM"].fillna("").astype(str) if "REM" in raw.columns else pd.Series("", index=raw.index)
    out = []
    for row, r in zip(codes.itertuples(index=False), rem):
        toks = {t.strip() for t in row if t.strip()}
        body = _METAR_SPLIT.split(r)[0]
        if _METAR_TS.search(body) and not any(t.startswith("TS") for t in toks):
            toks.add("TS(METAR)")
        out.append(" ".join(sorted(toks)))
    return pd.Series(out, index=raw.index)


def to_hourly(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    d = raw.copy()
    d["utc"] = pd.to_datetime(d["DATE"], errors="coerce")
    bad_ts = int(d["utc"].isna().sum())
    d = d.dropna(subset=["utc"])
    for c in NUM_COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    # 999 is NOAA's code for "variable / calm - no direction", not a real angle
    code999 = int((d["wind_direction"] == 999).sum())
    d.loc[d["wind_direction"] == 999, "wind_direction"] = np.nan
    d["ist"] = d["utc"] + IST_OFFSET
    d["hour"] = d["ist"].dt.floor("h")
    d["wx"] = _obs_wx(d)

    # --- observation-level standard columns (units converted) ---
    o = pd.DataFrame({
        "hour": d["hour"],
        "temperature_c": d["temperature"],
        "dew_point_c": d["dew_point_temperature"],
        "humidity_pct": d["relative_humidity"],
        "pressure_hpa": d["altimeter"].fillna(d["sea_level_pressure"]),
        "wind_speed_kmh": d["wind_speed"] * 3.6,
        "wind_direction_deg": d["wind_direction"],
        "wind_gust_kmh": d["wind_gust"] * 3.6,
        "precipitation_mm": d["precipitation"],
        "visibility_m": d["visibility"] * 1000,
    })
    # impossible values are blanked BEFORE averaging so one bad reading cannot hide inside a mean
    nullified = {}
    for col, (lo, hi) in VALID_RANGES.items():
        if col in o.columns:
            bad = (o[col] < lo) | (o[col] > hi)
            if bad.any():
                nullified[col] = int(bad.sum())
                o.loc[bad, col] = np.nan

    g = o.groupby("hour")
    out = pd.DataFrame({
        "temperature_c": g["temperature_c"].mean(),
        "dew_point_c": g["dew_point_c"].mean(),
        "humidity_pct": g["humidity_pct"].mean(),
        "pressure_hpa": g["pressure_hpa"].mean(),
        "wind_speed_kmh": g["wind_speed_kmh"].mean(),
        "wind_direction_deg": g["wind_direction_deg"].last(),
        "wind_gust_kmh": g["wind_gust_kmh"].max(),
        "precipitation_mm": g["precipitation_mm"].sum(min_count=1),
        "visibility_m": g["visibility_m"].min(),
        "obs_count": g.size(),
        "present_weather": d.groupby("hour")["wx"].agg(lambda x: " ".join(sorted(set(" ".join(x).split())))),
    })
    out.index.name = "timestamp"
    out = out.reset_index()
    num = out.select_dtypes("number").columns
    out[num] = out[num].round(2)

    st = raw["Station_name"].dropna().iloc[0] if "Station_name" in raw.columns and raw["Station_name"].notna().any() else "?"
    sid = raw["STATION"].dropna().iloc[0] if "STATION" in raw.columns else "?"
    out["data_source"] = f"NOAA NCEI GHCNh station {sid} ({st}), hourly aggregate of METAR obs, times in IST"
    info = {"raw_observations": int(len(raw)), "hourly_rows": int(len(out)), "unparseable_timestamps": bad_ts,
            "wind_direction_code_999_variable_or_calm": code999,
            "impossible_observations_set_blank": nullified}
    return out, info
