"""Weather-variable and weather-condition-code analysis.

IMPORTANT: a "thunderstorm-coded hour" here only means the data source's own
weather code says thunderstorm. It is a CANDIDATE label, not a validated target.
Rain is never treated as thunderstorm.
"""
from __future__ import annotations

import pandas as pd

from .config import (RAIN_PREFIXES, WX_PREFIX_NAMES, NUMERIC_COLS, SEASONS, SEASON_ORDER, THUNDER_METAR_REGEX,
                     THUNDER_WMO_CODES, TIMESTAMP, WMO_CODES)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    t = out[TIMESTAMP]
    out["year"], out["month"], out["hour"] = t.dt.year, t.dt.month, t.dt.hour
    out["season"] = pd.Categorical(t.dt.month.map(SEASONS), categories=SEASON_ORDER, ordered=True)
    return out


def available(df, cols=None):
    return [c for c in (cols or NUMERIC_COLS) if c in df.columns]


def monthly_climatology(df, cols=None) -> pd.DataFrame:
    d = add_time_features(df)
    return d.groupby("month")[available(df, cols)].mean().round(2)


def diurnal_profile(df, cols=None) -> pd.DataFrame:
    d = add_time_features(df)
    return d.groupby("hour")[available(df, cols)].mean().round(2)


def correlation_table(df, cols=None) -> pd.DataFrame:
    return df[available(df, cols)].corr().round(2)


# ----------------------------------------------------------------- weather codes
def thunder_candidate_flag(df: pd.DataFrame) -> pd.Series:
    """True where the source's own weather info mentions thunder. Candidate only."""
    flag = pd.Series(False, index=df.index)
    if "weather_code" in df.columns:
        flag |= df["weather_code"].isin(THUNDER_WMO_CODES)
    if "present_weather" in df.columns:
        flag |= df["present_weather"].fillna("").str.upper().str.contains(THUNDER_METAR_REGEX, regex=True)
    return flag


def weather_code_table(df: pd.DataFrame) -> pd.DataFrame:
    """Frequency of each numeric weather code with its WMO description."""
    if "weather_code" not in df.columns:
        return pd.DataFrame()
    s = df["weather_code"].dropna().astype(int)
    t = s.value_counts().rename_axis("weather_code").reset_index(name="count").sort_values("weather_code")
    t["percent"] = (t["count"] / len(s) * 100).round(3)
    t["description_WMO"] = t["weather_code"].map(WMO_CODES).fillna("Not in WMO table - check source docs")
    t["thunder_coded"] = t["weather_code"].isin(THUNDER_WMO_CODES)
    return t.reset_index(drop=True)


def present_weather_table(df: pd.DataFrame, top=25) -> pd.DataFrame:
    """Most common METAR present-weather strings (e.g. HZ, TSRA). Empty string = none reported."""
    if "present_weather" not in df.columns:
        return pd.DataFrame()
    s = df["present_weather"].fillna("").replace("", "(none reported)")
    t = s.value_counts().head(top).rename_axis("present_weather").reset_index(name="count")
    t["percent"] = (t["count"] / len(df) * 100).round(3)
    return t


def rain_vs_thunder(df: pd.DataFrame) -> dict:
    """Does rain imply a thunderstorm code? (It should NOT be assumed.)"""
    if "precipitation_mm" not in df.columns:
        return {"available": False, "reason": "No precipitation column."}
    flag = thunder_candidate_flag(df)
    if not flag.any():
        return {"available": False, "reason": "No thunderstorm-coded hours found in this dataset."}
    d = df.assign(thunder=flag)[["precipitation_mm", "thunder"]].dropna()
    d["rainy"] = d["precipitation_mm"] > 0
    ct = pd.crosstab(d["rainy"].map({True: "Rain > 0 mm", False: "No rain"}),
                     d["thunder"].map({True: "Thunder-coded", False: "Not thunder-coded"}))
    rainy, thunder = int(d["rainy"].sum()), int(d["thunder"].sum())
    both = int((d["rainy"] & d["thunder"]).sum())
    return {
        "available": True, "crosstab": ct,
        "rainy_hours": rainy, "thunder_coded_hours": thunder, "both": both,
        "pct_of_rainy_hours_thunder_coded": round(both / rainy * 100, 2) if rainy else None,
        "pct_of_thunder_hours_with_rain": round(both / thunder * 100, 2) if thunder else None,
    }


def thunder_by_period(df: pd.DataFrame, by: str) -> pd.DataFrame:
    """Count of thunder-coded hours by 'month', 'hour', 'season' or 'year'."""
    d = add_time_features(df)
    d["thunder_coded"] = thunder_candidate_flag(df)
    g = d.groupby(by, observed=False)["thunder_coded"].agg(["sum", "count"])
    g.columns = ["thunder_coded_hours", "total_hours"]
    g["percent_of_hours"] = (g["thunder_coded_hours"] / g["total_hours"] * 100).round(3)
    return g


def condition_group_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Mean weather variables for: thunder-coded / rain-not-thunder / dry. Descriptive only."""
    cols = available(df, [c for c in NUMERIC_COLS if c != "precipitation_mm"])
    flag = thunder_candidate_flag(df)
    if "precipitation_mm" not in df.columns:
        return pd.DataFrame()
    group = pd.Series("Dry (precip = 0)", index=df.index)
    group[df["precipitation_mm"] > 0] = "Rain, not thunder-coded"
    group[flag] = "Thunder-coded"
    out = df[cols].groupby(group).agg(["mean"]).round(2)
    out.columns = [c[0] for c in out.columns]
    out["hours"] = group.value_counts()
    return out


# ---------------------------------------------------------------- present-weather text
def _tokens(df: pd.DataFrame) -> pd.Series:
    if "present_weather" not in df.columns:
        return pd.Series([[]] * len(df), index=df.index)
    return df["present_weather"].fillna("").astype(str).str.split()


def present_weather_code_table(df: pd.DataFrame, top: int = 30) -> pd.DataFrame:
    """Frequency of each INDIVIDUAL present-weather code (e.g. HZ:05, TS:95)."""
    tok = _tokens(df).explode().dropna()
    tok = tok[tok != ""]
    if tok.empty:
        return pd.DataFrame()
    t = tok.value_counts().head(top).rename_axis("code").reset_index(name="hours_reported")
    t["percent_of_hours"] = (t["hours_reported"] / len(df) * 100).round(3)
    pref = t["code"].str.split(":").str[0]
    t["meaning"] = pref.map(WX_PREFIX_NAMES).fillna("numeric / other code - see NOAA docs")
    t["thunder"] = t["code"].str.startswith("TS")
    return t


def rain_code_flag(df: pd.DataFrame) -> pd.Series:
    """True where present-weather text reports rain/drizzle/shower (NOT thunder)."""
    pref = _tokens(df).map(lambda toks: any(t.split(":")[0] in RAIN_PREFIXES for t in toks))
    return pref.astype(bool)


def rain_code_vs_thunder(df: pd.DataFrame) -> dict:
    """How often does a rain/drizzle report coincide with a thunderstorm report?"""
    th, rain = thunder_candidate_flag(df), rain_code_flag(df)
    ct = pd.crosstab(rain.map({True: "Rain/drizzle reported", False: "No rain report"}),
                     th.map({True: "Thunder reported", False: "No thunder report"}))
    r, t, b = int(rain.sum()), int(th.sum()), int((rain & th).sum())
    return {"available": True, "crosstab": ct, "rain_hours": r, "thunder_hours": t, "both": b,
            "pct_rain_hours_with_thunder": round(b / r * 100, 2) if r else None,
            "pct_thunder_hours_with_rain": round(b / t * 100, 2) if t else None}


# ---------------------------------------------------------------- thunderstorm onsets
def hourly_regular(df: pd.DataFrame, cols=None) -> pd.DataFrame:
    """Regular 1-hour grid (missing hours stay NaN) + thunder flag (NaN when no observation)."""
    cols = available(df, cols)
    d = df.assign(_flag=thunder_candidate_flag(df).astype(float)).set_index(TIMESTAMP)
    d.index = d.index.floor("h")
    h = d[cols].groupby(level=0).mean()
    h["thunder"] = d["_flag"].groupby(level=0).max()
    return h.asfreq("h")


def thunder_onsets(flag: pd.Series, quiet_hours: int = 3) -> pd.DatetimeIndex:
    """First hour of each separate thunder spell (>= quiet_hours without thunder in between)."""
    hrs = flag[flag == 1].index
    if len(hrs) == 0:
        return pd.DatetimeIndex([])
    gap = pd.Series(hrs).diff() > pd.Timedelta(hours=quiet_hours)
    return pd.DatetimeIndex(pd.Series(hrs)[gap | (pd.Series(hrs).index == 0)].values)


def pre_event_profile(df: pd.DataFrame, lead_hours=(6, 3, 1, 0)) -> pd.DataFrame:
    """Average conditions N hours BEFORE thunder onset vs ordinary hours in the same months.

    Descriptive only: shows whether conditions differ before storms. It is not a model.
    """
    cols = [c for c in ["temperature_c", "dew_point_c", "humidity_pct", "pressure_hpa",
                        "wind_speed_kmh", "visibility_m"] if c in df.columns]
    h = hourly_regular(df, cols)
    if "dew_point_c" in h and "temperature_c" in h:
        h["dew_point_depression_c"] = h["temperature_c"] - h["dew_point_c"]
    if "pressure_hpa" in h:
        h["pressure_change_3h"] = h["pressure_hpa"] - h["pressure_hpa"].shift(3)
    onsets = thunder_onsets(h["thunder"])
    if len(onsets) == 0:
        return pd.DataFrame()
    vars_ = [c for c in h.columns if c != "thunder"]
    base_mask = h.index.month.isin(sorted(set(onsets.month))) & (h["thunder"] == 0)
    rows = {"ordinary hours (same months, no thunder)": h.loc[base_mask, vars_].mean()}
    for lead in lead_hours:
        idx = onsets - pd.Timedelta(hours=lead)
        rows[f"{lead} h before onset" if lead else "at onset"] = h.reindex(idx)[vars_].mean()
    out = pd.DataFrame(rows).T.round(2)
    out.insert(0, "n_samples", [int(base_mask.sum())] + [len(onsets)] * len(lead_hours))
    return out


def label_readiness(df: pd.DataFrame, horizons=(1, 3, 6)) -> pd.DataFrame:
    """How many usable rows/positives a 1/3/6-hour 'thunder reported' target would have.

    Uses the data provider's thunder reports as a CANDIDATE label. Counting only - no model.
    """
    from .future.targets import make_horizon_target
    h = hourly_regular(df)
    ev = h["thunder"]
    rows = []
    for k in horizons:
        y = make_horizon_target(ev.astype(float), k).dropna()
        rows.append({"horizon_h": k, "labelled_hours": int(len(y)), "positive_hours": int(y.sum()),
                     "positive_rate_pct": round(float(y.mean() * 100), 2) if len(y) else None})
    return pd.DataFrame(rows).set_index("horizon_h")
