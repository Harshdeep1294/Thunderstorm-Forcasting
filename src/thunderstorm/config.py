"""Central settings: paths, column aliases, weather-code tables."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
REPORTS = PROJECT_ROOT / "reports"

# Ahmedabad
LATITUDE, LONGITUDE = 23.0225, 72.5714
IEM_STATION = "VAAH"  # Sardar Vallabhbhai Patel Intl Airport (ICAO)

# Standard column names used everywhere in this project
TIMESTAMP = "timestamp"
NUMERIC_COLS = [
    "temperature_c", "dew_point_c", "humidity_pct", "pressure_hpa",
    "wind_speed_kmh", "wind_direction_deg", "wind_gust_kmh",
    "precipitation_mm", "visibility_m", "cloud_cover_pct",
]

# Raw column name (lower-case) -> standard name. First match wins.
ALIASES = {
    "timestamp": ["timestamp", "time", "datetime", "date_time", "valid", "date", "datetime_utc"],
    "temperature_c": ["temperature_c", "temperature_2m", "temp_c", "temp", "temperature", "air_temperature"],
    "dew_point_c": ["dew_point_c", "dew_point_2m", "dewpoint_c", "dew_point", "dewpoint"],
    "humidity_pct": ["humidity_pct", "relative_humidity_2m", "relative_humidity", "humidity", "rh", "relh"],
    "pressure_hpa": ["pressure_hpa", "pressure_msl", "mslp", "pressure", "surface_pressure"],
    "wind_speed_kmh": ["wind_speed_kmh", "wind_speed_10m", "wind_speed", "windspeed"],
    "wind_direction_deg": ["wind_direction_deg", "wind_direction_10m", "wind_direction", "wdir", "drct"],
    "wind_gust_kmh": ["wind_gust_kmh", "wind_gusts_10m", "wind_gust", "gust"],
    "precipitation_mm": ["precipitation_mm", "precipitation", "precip", "rain", "rainfall"],
    "visibility_m": ["visibility_m", "visibility"],
    "cloud_cover_pct": ["cloud_cover_pct", "cloud_cover", "cloudcover"],
    "weather_code": ["weather_code", "weathercode", "wmo_code", "wx_code"],
    "present_weather": ["present_weather", "wxcodes", "weather"],
}

# Plausibility ranges - used only to FLAG suspicious values, never to edit them
VALID_RANGES = {
    "temperature_c": (-5, 55), "dew_point_c": (-20, 40), "humidity_pct": (0, 100),
    "pressure_hpa": (850, 1100), "wind_speed_kmh": (0, 250), "wind_direction_deg": (0, 360),
    "wind_gust_kmh": (0, 300), "precipitation_mm": (0, 300), "visibility_m": (0, 100000),
    "cloud_cover_pct": (0, 100),
}

# WMO weather interpretation codes (as used by Open-Meteo)
WMO_CODES = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    56: "Light freezing drizzle", 57: "Dense freezing drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Heavy freezing rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm (slight/moderate)", 96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}
THUNDER_WMO_CODES = {95, 96, 99}
# METAR present-weather token: TS, TSRA, -TSRA, +TSRA, VCTS ...
THUNDER_METAR_REGEX = r"(?:^|[\s,;])(?:[-+]|VC)?TS"

SEASONS = {  # India Meteorological Department seasons
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Pre-monsoon", 4: "Pre-monsoon", 5: "Pre-monsoon",
    6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon",
    10: "Post-monsoon", 11: "Post-monsoon",
}
SEASON_ORDER = ["Winter", "Pre-monsoon", "Monsoon", "Post-monsoon"]

# Present-weather text prefixes found in NOAA GHCNh / METAR (e.g. "TS:95", "RA:61", "HZ:05")
WX_PREFIX_NAMES = {
    "TS": "Thunderstorm", "TS(METAR)": "Thunderstorm (from METAR text)", "SHRA": "Rain shower",
    "RA": "Rain", "DZ": "Drizzle", "HZ": "Haze", "FU": "Smoke", "BR": "Mist", "FG": "Fog",
    "DU": "Dust", "SA": "Sand", "SQ": "Squall", "GR": "Hail", "SH": "Shower",
}
RAIN_PREFIXES = {"RA", "SHRA", "DZ", "SH"}
STUDY_START = "2019-01-01"  # main study period used in the notebook (recent, mostly continuous years)

# Primary dataset for ML experiments: PSV-only pipeline output (2020-2026).
# The original raw CSV (data/raw/ahmedabad_vaah_ghcnh_hourly.csv) is kept untouched.
PRIMARY_DATASET = DATA_PROCESSED / "ghcnh_psv_2020_2026_hourly.csv"
