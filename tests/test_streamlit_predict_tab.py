"""
Tests for the Streamlit Predict tab helpers and app/streamlit_app.py integrity.
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from predict_helpers import (  # noqa: E402
    build_dataset_history_window,
    build_manual_history_df,
    fetch_live_iem_window,
    parse_iem_asos_response,
    plain_language_alert_level,
    sample_prediction_template_csv,
)
from thunderstorm.config import PRIMARY_DATASET  # noqa: E402
from thunderstorm.data_loader import load_weather_csv  # noqa: E402
from thunderstorm.future.predict import predict_next_hour  # noqa: E402


class TestStreamlitAppSyntaxAndWiring:

    def test_streamlit_app_parses_cleanly_and_has_predict_tab(self):
        src = (ROOT / "app" / "streamlit_app.py").read_text(encoding="utf-8")
        ast.parse(src)
        assert "🔮 Predict" in src
        assert "predict_next_hour" in src
        # Ensure app never imports training fit calls to retrain on launch
        assert "get_models(" not in src

    def test_predict_helpers_importable(self):
        csv_txt = sample_prediction_template_csv()
        df = pd.read_csv(pd.io.common.StringIO(csv_txt), keep_default_na=False)
        assert len(df) == 7
        assert "temperature_c" in df.columns


class TestPredictHelpersBehavior:

    def test_manual_history_preserves_unentered_intermediate_nans_and_runs_predict(self):
        if not (ROOT / "models" / "v2_manifest.json").exists():
            pytest.skip("Exported models under models/ not present")

        anchors = {
            0: {"temperature_c": 30.0, "dew_point_c": 24.0, "humidity_pct": 70.0,
                "pressure_hpa": 1003.5, "wind_speed_kmh": 42.0, "wind_direction_deg": 260.0},
            1: {"temperature_c": 34.0, "dew_point_c": 23.5, "humidity_pct": 54.0,
                "pressure_hpa": 1002.5, "wind_speed_kmh": 28.0, "wind_direction_deg": 250.0},
            3: {"temperature_c": 37.0, "dew_point_c": 22.5, "humidity_pct": 43.0,
                "pressure_hpa": 1002.5, "wind_speed_kmh": 18.0, "wind_direction_deg": 230.0},
            6: {"temperature_c": 38.0, "dew_point_c": 21.0, "humidity_pct": 37.0,
                "pressure_hpa": 1004.0, "wind_speed_kmh": 12.0, "wind_direction_deg": 210.0},
        }
        man_df = build_manual_history_df(
            "2025-05-05 18:00:00",
            anchors,
            thunder_now=True,
            thunder_lag1h=False,
            thunder_lag3h=False,
        )
        # Intermediate hours (t-5h, t-4h, t-2h -> row indices 1, 2, 4) must remain NaN
        assert man_df["temperature_c"].iloc[[1, 2, 4]].isna().all()
        assert man_df["thunder"].iloc[[0, 1, 2, 4]].isna().all()

        res = predict_next_hour(
            man_df,
            issue_time="2025-05-05 18:00:00",
            models_dir=ROOT / "models",
            include_shap=True,
            require_contiguous_7h_thunder=False,
            override_hours_since_last_thunder=0.0,
        )
        assert res["persistence_baseline"]["alert"] == "yes"
        assert res["models"]["random_forest"]["shap_top_drivers"]["available"] is True

    def test_template_csv_runs_end_to_end(self):
        if not (ROOT / "models" / "v2_manifest.json").exists():
            pytest.skip("Exported models under models/ not present")

        csv_txt = sample_prediction_template_csv()
        df_tmpl, _ = load_weather_csv(pd.io.common.StringIO(csv_txt))
        res = predict_next_hour(df_tmpl, models_dir=ROOT / "models", include_shap=False)
        assert res["predicted_target_hour"] == "2025-05-05 21:00:00"

    def test_dataset_history_window_and_actual_outcome(self):
        if not PRIMARY_DATASET.exists():
            pytest.skip("Primary dataset not present")
        df_raw, _ = load_weather_csv(str(PRIMARY_DATASET))
        win_df, actual = build_dataset_history_window(df_raw, "2025-05-05 20:00:00", lookback_hours=24)
        assert win_df["timestamp"].max() <= pd.Timestamp("2025-05-05 20:59:59")
        assert actual["observed"] is True
        assert actual["target_hour"] == "2025-05-05 21:00:00"
        assert actual["thunder"] == 1

    def test_parse_iem_asos_response_and_graceful_live_failure(self, monkeypatch):
        sample_iem = (
            "station,valid,tmpf,dwpf,relh,drct,sknt,gust,p01i,mslp,vsby,wxcodes\n"
            "VAAH,2026-06-02 01:00,86.0,75.2,70.0,220,10.0,M,0.00,1005.0,4.0,M\n"
            "VAAH,2026-06-02 02:00,82.4,75.2,80.0,240,15.0,22.0,T,1004.0,2.0,TSRA\n"
        )
        parsed = parse_iem_asos_response(sample_iem)
        assert len(parsed) == 2
        assert parsed["temperature_c"].iloc[0] == pytest.approx(30.0, abs=0.1)
        assert parsed["present_weather"].iloc[1] == "TSRA"

        # Simulate network failure cleanly
        import requests
        def _fail(*args, **kwargs):
            raise requests.ConnectionError("offline")
        monkeypatch.setattr(requests, "get", _fail)
        with pytest.raises(RuntimeError, match="Live IEM fetch unavailable"):
            fetch_live_iem_window()

    def test_plain_language_alert_level(self):
        thrs = {"max_f1": 0.50, "recall_ge70": 0.13, "precision_ge50": 0.31}
        assert "Elevated" in plain_language_alert_level(0.60, thrs)
        assert "Watch" in plain_language_alert_level(0.25, thrs)
        assert "Low" in plain_language_alert_level(0.05, thrs)
