"""Download FREE hourly historical weather for Ahmedabad from Open-Meteo (no API key).

Source: https://open-meteo.com  (historical weather API, ERA5 reanalysis; free for
non-commercial use, attribution required: "Weather data by Open-Meteo.com", CC BY 4.0).

NOTE: this is MODEL-BASED reanalysis data on a grid, not a weather-station record.
Its weather_code is model-derived, so thunderstorm codes are candidates only.

Run on your own laptop (needs internet):
    python scripts/download_open_meteo.py --start 2019-01-01 --end 2024-12-31
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from thunderstorm.config import DATA_RAW, LATITUDE, LONGITUDE  # noqa: E402

URL = "https://archive-api.open-meteo.com/v1/archive"
VARS = ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "pressure_msl",
        "wind_speed_10m", "wind_direction_10m", "wind_gusts_10m", "precipitation",
        "cloud_cover", "visibility", "weather_code"]


def fetch_chunk(start, end, variables):
    params = {"latitude": LATITUDE, "longitude": LONGITUDE, "start_date": start, "end_date": end,
              "hourly": ",".join(variables), "timezone": "Asia/Kolkata"}
    r = requests.get(URL, params=params, timeout=60)
    if r.status_code == 400 and "visibility" in variables:  # variable not offered by archive
        print("  'visibility' not available from this endpoint - retrying without it.")
        return fetch_chunk(start, end, [v for v in variables if v != "visibility"])
    r.raise_for_status()
    return pd.DataFrame(r.json()["hourly"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2024-12-31")
    ap.add_argument("--out", default=str(DATA_RAW / "ahmedabad_open_meteo.csv"))
    a = ap.parse_args()

    years = range(pd.Timestamp(a.start).year, pd.Timestamp(a.end).year + 1)
    frames = []
    try:
        for y in years:
            s = max(pd.Timestamp(a.start), pd.Timestamp(f"{y}-01-01")).strftime("%Y-%m-%d")
            e = min(pd.Timestamp(a.end), pd.Timestamp(f"{y}-12-31")).strftime("%Y-%m-%d")
            print(f"Downloading {s} -> {e} ...")
            frames.append(fetch_chunk(s, e, VARS))
            time.sleep(1)  # be polite to the free service
    except requests.RequestException as exc:
        sys.exit(f"Download failed: {exc}\nCheck your internet connection and try again.")

    df = pd.concat(frames, ignore_index=True)
    df["data_source"] = "Open-Meteo ERA5 reanalysis (Ahmedabad grid point, times in IST)"
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"Saved {len(df):,} rows to {a.out}")


if __name__ == "__main__":
    main()
