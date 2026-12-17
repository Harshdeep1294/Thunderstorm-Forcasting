"""Download FREE real airport observations (METAR) for Ahmedabad (VAAH) from the
Iowa Environmental Mesonet (Iowa State University). No API key.

Why this one: real station observations including present-weather text such as
'TS' / 'TSRA', which is more useful for thunderstorm research than reanalysis.
Caveats: observations are every 30-60 min (this script resamples to hourly),
precipitation is often missing for Indian stations, and gaps are common.

Run on your own laptop (needs internet):
    python scripts/download_iem_metar.py --start 2019-01-01 --end 2024-12-31
"""
import argparse
import io
import sys
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thunderstorm.config import DATA_RAW, IEM_STATION  # noqa: E402

URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
FIELDS = ["tmpf", "dwpf", "relh", "drct", "sknt", "gust", "p01i", "mslp", "vsby", "wxcodes"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--station", default=IEM_STATION)
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--out", default=str(DATA_RAW / "ahmedabad_iem_metar_hourly.csv"))
    a = ap.parse_args()
    s, e = pd.Timestamp(a.start), pd.Timestamp(a.end) + pd.Timedelta(days=1)

    params = [("station", a.station)] + [("data", f) for f in FIELDS] + [
        ("year1", s.year), ("month1", s.month), ("day1", s.day),
        ("year2", e.year), ("month2", e.month), ("day2", e.day),
        ("tz", "Asia/Kolkata"), ("format", "onlycomma"), ("latlon", "no"),
        ("missing", "M"), ("trace", "T"), ("direct", "no"),
        ("report_type", 3), ("report_type", 4)]
    print("Requesting data from IEM (can take a minute)...")
    try:
        r = requests.get(URL, params=params, timeout=300)
        r.raise_for_status()
    except requests.RequestException as exc:
        sys.exit(f"Download failed: {exc}\nCheck your internet connection and try again.")

    raw = pd.read_csv(io.StringIO(r.text), na_values=["M", ""], low_memory=False)
    if raw.empty or "valid" not in raw.columns:
        sys.exit(f"No data returned for station {a.station}. Try the Open-Meteo script instead.")

    raw["valid"] = pd.to_datetime(raw["valid"], errors="coerce")
    for c in FIELDS[:-1]:
        raw[c] = pd.to_numeric(raw[c].replace("T", 0.0), errors="coerce")
    raw = raw.dropna(subset=["valid"])
    raw["hour"] = raw["valid"].dt.floor("h")

    g = raw.groupby("hour")
    out = pd.DataFrame({
        "timestamp": g["valid"].min().dt.floor("h"),
        "temperature_c": ((g["tmpf"].mean() - 32) * 5 / 9).round(2),
        "dew_point_c": ((g["dwpf"].mean() - 32) * 5 / 9).round(2),
        "humidity_pct": g["relh"].mean().round(1),
        "pressure_hpa": g["mslp"].mean().round(1),
        "wind_speed_kmh": (g["sknt"].mean() * 1.852).round(1),
        "wind_direction_deg": g["drct"].mean().round(0),
        "wind_gust_kmh": (g["gust"].max() * 1.852).round(1),
        "precipitation_mm": (g["p01i"].max() * 25.4).round(2),
        "visibility_m": (g["vsby"].mean() * 1609.34).round(0),
        "present_weather": g["wxcodes"].agg(lambda x: " ".join(sorted({str(v) for v in x.dropna()}))),
    }).reset_index(drop=True)
    out["data_source"] = f"IEM ASOS/METAR station {a.station} (hourly aggregate, times in IST)"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"Saved {len(out):,} hourly rows to {a.out}")


if __name__ == "__main__":
    main()
