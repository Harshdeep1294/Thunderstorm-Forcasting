"""
Tests for Fix Step 4 hygiene, requirements pinning, data/raw cleanliness,
and the manual label-validation spot-check helper.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from thunderstorm.config import DATA_RAW, PRIMARY_DATASET  # noqa: E402
from sample_events_for_spot_check import build_spot_check_sample  # noqa: E402


class TestHygieneAndRequirements:

    def test_no_bak_files_in_data_raw(self):
        bak_files = list(DATA_RAW.glob("*.bak"))
        assert bak_files == [], f"Unexpected .bak files in data/raw: {bak_files}"

    def test_primary_raw_csv_and_psv_files_intact(self):
        assert (DATA_RAW / "ahmedabad_vaah_ghcnh_hourly.csv").exists()
        psv_files = sorted(DATA_RAW.glob("GHCNh_INMU0020507_*.psv"))
        assert len(psv_files) >= 7

    def test_requirements_txt_pins_key_packages(self):
        req_text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        for pkg in ("scikit-learn==", "xgboost==", "shap==", "streamlit==", "pytest==", "pandas==", "numpy=="):
            assert pkg in req_text, f"Expected exact pin for {pkg} in requirements.txt"


class TestSpotCheckSampler:

    def test_deterministic_sample_leaves_external_verdicts_blank(self):
        ts = pd.date_range("2025-06-01 00:00", periods=12, freq="h")
        df_raw = pd.DataFrame({
            "timestamp": ts,
            "present_weather": ["", "TS:95", "", "TSRA:95", "", "RA:61", "", "HZ:05", "", "RA:61", "", ""],
            "temperature_c": [32.0] * 12,
            "dew_point_c": [24.0] * 12,
            "humidity_pct": [70.0] * 12,
            "pressure_hpa": [1005.0] * 12,
            "wind_speed_kmh": [15.0] * 12,
        })
        # Origins t = 00:00..10:00 -> targets t+1h = 01:00..11:00
        rf_preds = pd.DataFrame({
            "timestamp": ts[:11],
            "y_true": [1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],   # 01:00=TS, 03:00=TSRA
            "y_pred": [1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],   # hit at 00:00->01:00, miss at 02:00->03:00, FA at 06:00->07:00
            "y_prob": [0.6, 0.1, 0.2, 0.1, 0.2, 0.1, 0.45, 0.1, 0.1, 0.1, 0.1],
        })
        s1 = build_spot_check_sample(df_raw, rf_preds, per_category=2, random_state=42)
        s2 = build_spot_check_sample(df_raw, rf_preds, per_category=2, random_state=42)
        pd.testing.assert_frame_equal(s1, s2)

        assert set(s1["spot_check_category"]) == {
            "confirmed_ts_rf_hit",
            "confirmed_ts_rf_miss",
            "false_alarm_no_ts",
            "rain_without_ts_negative",
        }
        # External IMD / lightning columns must be strictly blank (never fabricated)
        for col in ("imd_bulletin_match", "lightning_network_match", "reviewer_verdict", "notes"):
            assert (s1[col] == "").all()

    def test_generated_spot_check_csv_if_present(self):
        out_csv = ROOT / "reports" / "label_validation_spot_check_sample.csv"
        if not out_csv.exists():
            pytest.skip("Spot-check CSV not generated yet")
        df = pd.read_csv(out_csv, keep_default_na=False)
        assert len(df) > 0
        for col in ("imd_bulletin_match", "lightning_network_match", "reviewer_verdict", "notes"):
            assert (df[col] == "").all()
