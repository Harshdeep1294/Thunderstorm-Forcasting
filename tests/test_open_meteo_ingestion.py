"""Tests for optional Open-Meteo forecast input parsing."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from predict_helpers import parse_open_meteo_forecast_response


def test_parse_open_meteo_hourly_payload_to_model_schema():
    payload = {
        "hourly": {
            "time": ["2026-12-12T08:00", "2026-12-12T09:00"],
            "temperature_2m": [29.0, 30.0],
            "dew_point_2m": [20.0, 21.0],
            "relative_humidity_2m": [55, 58],
            "pressure_msl": [1005.0, 1004.0],
            "wind_speed_10m": [10.0, 12.0],
            "wind_direction_10m": [180, 190],
            "weather_code": [2, 95],
        }
    }
    result = parse_open_meteo_forecast_response(payload)
    assert list(result["timestamp"]) == list(pd.to_datetime(payload["hourly"]["time"]))
    assert result.loc[1, "weather_code"] == 95
    assert result.loc[0, "temperature_c"] == 29.0
    assert "not station observations" in result.loc[0, "data_source"]


def test_parse_open_meteo_rejects_missing_weather_variables():
    with pytest.raises(RuntimeError, match="missing required variables"):
        parse_open_meteo_forecast_response({"hourly": {"time": ["2026-12-12T08:00"]}})
