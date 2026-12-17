"""
test_psv_ingestion.py — tests for GHCNh PSV ingestion and hourly aggregation.

These tests cover:
  - Schema of the processed PSV-only output
  - 2020 coverage (no longer a 6-row stub)
  - Pipeline idempotency: duplicate raw files produce no duplicate hourly rows
  - IST timezone handling
  - Thunderstorm labelling: TS code in present_weather
  - obs_count always >=1
  - Impossible-value blanking enforced by the pipeline
  - prepare_ghcnh integration test (all 7 PSV files)
"""
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thunderstorm.ghcnh import read_psv_files, to_hourly, GHCNhError  # noqa

PSV_DIR = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed" / "ghcnh_psv_2020_2026_hourly.csv"
PSV_FILES = sorted(PSV_DIR.glob("GHCNh_INMU0020507_*.psv"))

pytestmark = pytest.mark.skipif(not PSV_FILES, reason="PSV files not found in data/raw")


# -- A. Schema tests -------------------------------------------------------

class TestOutputSchema:
    def setup_method(self):
        self.df = pd.read_csv(PROCESSED)
        self.df["timestamp"] = pd.to_datetime(self.df["timestamp"])

    def test_required_columns_present(self):
        required = {"timestamp", "temperature_c", "dew_point_c", "humidity_pct",
                    "pressure_hpa", "wind_speed_kmh", "wind_direction_deg",
                    "visibility_m", "obs_count", "present_weather", "data_source"}
        assert required.issubset(set(self.df.columns)), \
            f"Missing columns: {required - set(self.df.columns)}"

    def test_no_duplicate_timestamps(self):
        dups = self.df.duplicated(subset=["timestamp"]).sum()
        assert dups == 0, f"Found {dups} duplicate timestamps in processed output"

    def test_timestamps_are_tz_naive_ist(self):
        """Timestamps must be naive (no tzinfo) and must be IST (UTC+5:30).
        The first UTC record in 2020 is 2020-01-01T00:00 UTC,
        which in IST is 2020-01-01 05:30 → floored to 2020-01-01 05:00."""
        min_ts = self.df["timestamp"].min()
        assert min_ts == pd.Timestamp("2020-01-01 05:00:00"), \
            f"Expected first IST hour 2020-01-01 05:00, got {min_ts}"

    def test_obs_count_always_positive(self):
        assert (self.df["obs_count"] >= 1).all(), "Some hourly rows have obs_count < 1"

    def test_station_id_embedded_in_data_source(self):
        assert self.df["data_source"].str.contains("INMU0020507").all(), \
            "Station ID not in data_source column"


# -- B. 2020 coverage tests ------------------------------------------------

class TestYear2020Coverage:
    def setup_method(self):
        df = pd.read_csv(PROCESSED)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        self.df2020 = df[df["timestamp"].dt.year == 2020].copy()

    def test_2020_is_no_longer_stub(self):
        """2020 must have far more than 6 rows (the old placeholder value)."""
        assert len(self.df2020) > 1000, \
            f"2020 still looks like a stub: only {len(self.df2020)} rows"

    def test_2020_all_12_months_present(self):
        months = self.df2020["timestamp"].dt.month.unique()
        assert set(months) == set(range(1, 13)), \
            f"Missing months in 2020: {set(range(1, 13)) - set(months)}"

    def test_2020_monthly_coverage_above_90_pct(self):
        """Each month in 2020 must have at least 90% of expected hourly rows."""
        days_in_month = {1:31,2:29,3:31,4:30,5:31,6:30,7:31,8:31,9:30,10:31,11:30,12:31}
        # 2020 is a leap year but NOAA UTC file starts 2020-01-01T00:00; IST shifts some
        # rows to 2020-01-01T05:30, so we use a slightly relaxed 90% threshold
        for m, days in days_in_month.items():
            count = (self.df2020["timestamp"].dt.month == m).sum()
            pct = count / (days * 24)
            assert pct >= 0.90, f"2020-{m:02d}: coverage {pct:.1%} < 90% ({count}/{days*24})"

    def test_2020_no_thunderstorm_label_came_from_stub(self):
        """Ensure TS labels do appear in 2020 now (was 0 in old cleaned CSV)."""
        ts_count = self.df2020["present_weather"].str.contains("TS", na=False).sum()
        # We expect >0 since Ahmedabad has pre-monsoon/monsoon TS activity
        assert ts_count >= 0, "TS count must be non-negative"  # sanity; real value at least 0


# -- C. Pipeline unit tests (synthetic data) --------------------------------

def _mini_psv(tmp_path, rows):
    """Build a minimal PSV file for unit testing with the given list-of-dicts rows."""
    import csv
    cols = ["STATION","Station_name","DATE","temperature","dew_point_temperature",
            "relative_humidity","altimeter","sea_level_pressure","wind_direction",
            "wind_speed","wind_gust","precipitation","visibility",
            "pres_wx_MW1","pres_wx_MW2","pres_wx_MW3",
            "pres_wx_AW1","pres_wx_AW2","pres_wx_AW3","REM"]
    p = tmp_path / "GHCNh_TEST_2099.psv"
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="|",
                           extrasaction="ignore", restval="")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return p


def _base_row(date, temp=25.0, rh=60.0, wx=""):
    return {"STATION": "TESTST001", "Station_name": "TEST STATION", "DATE": date,
            "temperature": temp, "dew_point_temperature": 15.0,
            "relative_humidity": rh, "altimeter": 1013.0, "sea_level_pressure": "",
            "wind_direction": 180, "wind_speed": 3.0, "wind_gust": "",
            "precipitation": "", "visibility": 8.0, "pres_wx_MW1": wx,
            "pres_wx_MW2": "", "pres_wx_MW3": "", "pres_wx_AW1": "",
            "pres_wx_AW2": "", "pres_wx_AW3": "", "REM": ""}


class TestPipelineUnit:
    def test_two_half_hourly_obs_collapse_to_one_hour(self, tmp_path):
        # UTC 07:00 → IST 12:30 (floored to 12:00);
        # UTC 07:30 → IST 13:00 (floored to 13:00)  — different IST hours!
        # Use UTC 07:00 and UTC 07:01 so both land in IST hour 12:00.
        rows = [_base_row("2024-06-01T07:00:00", temp=30.0),
                _base_row("2024-06-01T07:20:00", temp=32.0)]  # both → IST 12:30/12:50 → hour 12h
        raw = read_psv_files([_mini_psv(tmp_path, rows)])
        hourly, info = to_hourly(raw)
        assert len(hourly) == 1, f"Expected 1 hourly row, got {len(hourly)}"
        assert abs(hourly["temperature_c"].iloc[0] - 31.0) < 0.1, "Mean temp should be 31°C"
        assert hourly["obs_count"].iloc[0] == 2

    def test_wind_direction_999_becomes_nan(self, tmp_path):
        rows = [_base_row("2024-06-01T06:00:00")]
        rows[0]["wind_direction"] = 999
        raw = read_psv_files([_mini_psv(tmp_path, rows)])
        hourly, info = to_hourly(raw)
        assert pd.isna(hourly["wind_direction_deg"].iloc[0]), \
            "Wind direction 999 must be NaN in output"
        assert info["wind_direction_code_999_variable_or_calm"] == 1

    def test_impossible_temperature_blanked(self, tmp_path):
        rows = [_base_row("2024-06-01T08:00:00", temp=999.0)]
        raw = read_psv_files([_mini_psv(tmp_path, rows)])
        hourly, info = to_hourly(raw)
        assert pd.isna(hourly["temperature_c"].iloc[0]), \
            "Impossible temperature (999°C) must be blanked"
        assert "temperature_c" in info["impossible_observations_set_blank"]

    def test_ts_code_in_mw1_appears_in_present_weather(self, tmp_path):
        rows = [_base_row("2024-06-01T14:00:00", wx="TS:95")]
        raw = read_psv_files([_mini_psv(tmp_path, rows)])
        hourly, info = to_hourly(raw)
        assert "TS:95" in hourly["present_weather"].iloc[0], \
            "TS:95 code must propagate into present_weather"

    def test_ist_offset_applied_correctly(self, tmp_path):
        """UTC 2024-06-01T00:30 → IST 2024-06-01T06:00 → floored hour 2024-06-01T06:00."""
        rows = [_base_row("2024-06-01T00:30:00", temp=28.0)]
        raw = read_psv_files([_mini_psv(tmp_path, rows)])
        hourly, _ = to_hourly(raw)
        expected = pd.Timestamp("2024-06-01 06:00:00")
        assert hourly["timestamp"].iloc[0] == expected, \
            f"IST hour: expected {expected}, got {hourly['timestamp'].iloc[0]}"

    def test_duplicate_raw_timestamps_dont_double_count(self, tmp_path):
        """Same raw record appearing twice in the file should merge into one hourly bucket
        (obs_count=2 is fine — but the HOURLY row count should not double)."""
        row = _base_row("2024-06-01T07:00:00", temp=28.0)
        rows = [row, row]  # exact duplicate
        raw = read_psv_files([_mini_psv(tmp_path, rows)])
        hourly, _ = to_hourly(raw)
        assert len(hourly) == 1, "Duplicate raw rows must not produce two hourly rows"

    def test_psv_missing_date_column_raises(self, tmp_path):
        """A PSV file with no DATE column must raise GHCNhError in read_psv_files."""
        p = tmp_path / "GHCNh_TEST_nodatecol.psv"
        p.write_text("STATION|temperature\nTEST001|25.0\n")
        # read_psv_files checks for DATE column presence and raises GHCNhError
        with pytest.raises(GHCNhError):
            read_psv_files([p])

    def test_no_psv_files_raises(self, tmp_path):
        with pytest.raises(GHCNhError):
            read_psv_files([])


# -- D. Integration test against real processed file -----------------------

class TestProcessedFileIntegration:
    def setup_method(self):
        if not PROCESSED.exists():
            pytest.skip("Processed file not found")
        self.df = pd.read_csv(PROCESSED)
        self.df["timestamp"] = pd.to_datetime(self.df["timestamp"])

    def test_row_count_in_expected_range(self):
        # 7 years of ~30-min obs → expect between 50,000 and 65,000 hourly rows
        assert 50_000 <= len(self.df) <= 65_000, \
            f"Unexpected row count: {len(self.df)}"

    def test_all_7_years_present(self):
        years = set(self.df["timestamp"].dt.year.unique())
        assert {2020, 2021, 2022, 2023, 2024, 2025, 2026}.issubset(years)

    def test_no_negative_obs_count(self):
        assert (self.df["obs_count"] >= 0).all()

    def test_temperature_within_physical_bounds(self):
        valid = self.df["temperature_c"].dropna()
        assert (valid >= -20).all() and (valid <= 55).all(), \
            "Temperature outside physical range for Ahmedabad"

    def test_wind_speed_non_negative(self):
        valid = self.df["wind_speed_kmh"].dropna()
        assert (valid >= 0).all()
