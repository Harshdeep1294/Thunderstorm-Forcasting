"""
Tests for src/thunderstorm/future/predict.py (1-hour-ahead inference module).

Covers:
1. Parity test: predicting from a stored historical window ending at a held-out
   test timestamp matches the pipeline's saved test probability & alert
   decision in reports/model_comparison_predictions/*.csv and persistence.
2. Input-validation tests:
   - Empty DataFrame / missing timestamp column / missing meteorological cols
   - Fewer than 7 consecutive hours -> PredictionInputError
   - Gap or NaN inside the required 7-hour lag window -> PredictionInputError
   - Missing thunder/weather-code source (only rain column) -> PredictionInputError
   - Out-of-range meteorological reading (e.g. temp=99 C) -> PredictionInputError
   - Unparseable timestamp -> PredictionInputError
3. Structured output checks:
   - 1h ahead horizon labels & research disclaimer present
   - Alerts returned at max_f1, recall_ge70, precision_ge50
   - SHAP top drivers computed cleanly (or graceful fallback if unavailable)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thunderstorm.config import PRIMARY_DATASET, REPORTS              # noqa: E402
from thunderstorm.data_loader import load_weather_csv                 # noqa: E402
from thunderstorm.future.predict import (                             # noqa: E402
    DEFAULT_MODELS,
    PredictionInputError,
    compute_single_hour_shap,
    predict_next_hour,
)

MODELS_DIR = ROOT / "models"
PRED_DIR = REPORTS / "model_comparison_predictions"


def _synthetic_valid_window(n_hours: int = 10, start: str = "2025-06-14 12:00") -> pd.DataFrame:
    ts = pd.date_range(start, periods=n_hours, freq="h")
    pw = [""] * n_hours
    pw[-2] = "TS:95"
    return pd.DataFrame({
        "timestamp": ts,
        "temperature_c": np.linspace(34.0, 29.0, n_hours),
        "dew_point_c": np.full(n_hours, 24.0),
        "humidity_pct": np.linspace(55.0, 82.0, n_hours),
        "pressure_hpa": np.linspace(1004.0, 1001.0, n_hours),
        "wind_speed_kmh": np.linspace(10.0, 28.0, n_hours),
        "wind_direction_deg": np.full(n_hours, 220.0),
        "present_weather": pw,
    })


class TestPredictInputValidation:

    def test_rejects_empty_dataframe(self):
        with pytest.raises(PredictionInputError, match="non-empty"):
            predict_next_hour(pd.DataFrame(), include_shap=False)

    def test_rejects_fewer_than_7_hours(self):
        df_short = _synthetic_valid_window(n_hours=6)
        with pytest.raises(PredictionInputError, match="7 consecutive"):
            predict_next_hour(df_short, include_shap=False)

    def test_rejects_missing_meteorological_column(self):
        df = _synthetic_valid_window(10).drop(columns=["pressure_hpa"])
        with pytest.raises(PredictionInputError, match="pressure_hpa"):
            predict_next_hour(df, include_shap=False)

    def test_rejects_rain_only_without_weather_or_thunder_source(self):
        df = _synthetic_valid_window(10).drop(columns=["present_weather"])
        df["precipitation_mm"] = 5.0
        with pytest.raises(PredictionInputError, match="rain columns are never a valid proxy"):
            predict_next_hour(df, include_shap=False)

    def test_allows_intermittent_missing_meteorological_values_for_fitted_imputer(self):
        df = _synthetic_valid_window(10)
        # Keep pressure observations in the 7-hour window, but leave the
        # issue hour and some lag anchors missing as can happen in live METAR.
        df.loc[df.index[-1], "pressure_hpa"] = np.nan
        df.loc[df.index[-3], "pressure_hpa"] = np.nan
        result = predict_next_hour(df, include_shap=False)
        assert result["horizon_h"] == 1
        assert 0.0 <= result["models"]["logistic_regression"]["probability"] <= 1.0

    def test_rejects_meteorological_variable_missing_for_entire_window(self):
        df = _synthetic_valid_window(10)
        df.loc[df.index[-7:], "pressure_hpa"] = np.nan
        with pytest.raises(PredictionInputError, match="No usable meteorological reading"):
            predict_next_hour(df, include_shap=False)

    def test_rejects_implausible_meteorological_range(self):
        df = _synthetic_valid_window(10)
        df.loc[3, "temperature_c"] = 99.0  # > max plausible 55 C
        with pytest.raises(PredictionInputError, match="plausible range"):
            predict_next_hour(df, include_shap=False)

    def test_rejects_issue_time_not_present_in_history(self):
        df = _synthetic_valid_window(n_hours=10)
        missing_issue = pd.Timestamp(df["timestamp"].max()) + pd.Timedelta(hours=1)
        with pytest.raises(PredictionInputError, match="No weather observation exists"):
            predict_next_hour(df, issue_time=missing_issue, include_shap=False)

    def test_rejects_gap_inside_required_7h_window(self):
        df = _synthetic_valid_window(10)
        # Drop hour t-2 inside the last 7 hours -> NaN row on asfreq('h')
        df = df.drop(index=7).reset_index(drop=True)
        with pytest.raises(PredictionInputError, match="Unobserved thunder state"):
            predict_next_hour(df, include_shap=False)

    def test_graceful_shap_fallback_for_unsupported_estimator(self):
        class _Dummy:
            pass
        out = compute_single_hour_shap(_Dummy(), np.zeros((1, 50)), [f"f{i}" for i in range(50)], "unknown_model")
        assert out["available"] is False
        assert "Unsupported" in out["reason"] or "not installed" in out["reason"]


class TestPredictParityAndStructure:

    def test_predict_from_synthetic_minimum_7_rows(self):
        if not (MODELS_DIR / "v2_manifest.json").exists():
            pytest.skip("Exported models under models/ not present")

        df_7 = _synthetic_valid_window(n_hours=7)
        res = predict_next_hour(df_7, include_shap=True)

        assert res["horizon_h"] == 1
        assert res["forecast_horizon"] == "1h ahead (t + 1h)"
        assert res["issue_time"] == "2025-06-14 18:00:00"
        assert res["predicted_target_hour"] == "2025-06-14 19:00:00"
        assert "NOT operationally validated" in res["research_disclaimer"]
        assert res["persistence_baseline"]["alert"] in ("yes", "no")

        for name in DEFAULT_MODELS:
            m = res["models"][name]
            assert 0.0 <= m["probability"] <= 1.0
            for crit in ("max_f1", "recall_ge70", "precision_ge50"):
                assert crit in m["alerts"]
                assert m["alerts"][crit]["decision"] in ("yes", "no")
            assert m["shap_top_drivers"]["available"] is True
            assert len(m["shap_top_drivers"]["top_features"]) == 8

    @pytest.mark.parametrize("issue_ts_str", [
        "2025-05-05 20:00:00",   # storm hour -> RF hit in test set
        "2025-07-06 16:00:00",   # RF onset detection (persistence=0, RF=1)
        "2026-06-02 03:00:00",   # 2026 monsoon storm (Option A preserved)
    ])
    def test_parity_with_saved_test_predictions(self, issue_ts_str):
        """Predict from a historical GHCNh window ending at issue_ts_str and
        verify exact match against reports/model_comparison_predictions/*.csv."""
        if not (PRIMARY_DATASET.exists() and (MODELS_DIR / "v2_manifest.json").exists()):
            pytest.skip("Dataset or exported models not present")

        df_raw, _ = load_weather_csv(str(PRIMARY_DATASET))
        issue_ts = pd.Timestamp(issue_ts_str)
        # Provide 8 days (192 h) ending at issue_ts so hours_since_last_thunder (cap 168 h)
        # matches full historical context identically
        win_start = issue_ts - pd.Timedelta(hours=192)
        window_df = df_raw[
            (df_raw["timestamp"] >= win_start) & (df_raw["timestamp"] <= issue_ts)
        ].copy()

        res = predict_next_hour(window_df, issue_time=issue_ts, include_shap=True)
        assert res["issue_time"] == issue_ts_str
        assert res["predicted_target_hour"] == str(issue_ts + pd.Timedelta(hours=1))

        # Verify persistence parity
        pers_df = pd.read_csv(PRED_DIR / "persistence_predictions.csv")
        pers_row = pers_df[pers_df["timestamp"] == issue_ts_str].iloc[0]
        assert res["persistence_baseline"]["prior_hour_thunder"] == int(pers_row["y_pred"])

        # Verify all 4 ML models reproduce exact saved CSV probability & alert decision
        for name in DEFAULT_MODELS:
            saved = pd.read_csv(PRED_DIR / f"{name}_predictions.csv")
            row = saved[saved["timestamp"] == issue_ts_str].iloc[0]
            pred_prob = res["models"][name]["probability"]
            assert round(pred_prob, 4) == pytest.approx(float(row["y_prob"]), abs=1e-4), (
                f"{name} at {issue_ts_str}: predict_next_hour={pred_prob} vs CSV={row['y_prob']}"
            )
            pred_alert = 1 if res["models"][name]["alerts"]["max_f1"]["decision"] == "yes" else 0
            assert pred_alert == int(row["y_pred"])
