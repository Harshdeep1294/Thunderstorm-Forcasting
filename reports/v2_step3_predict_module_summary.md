# Model v2 Inference Module Summary (`src/thunderstorm/future/predict.py`)

**Date:** 2026-12-07
**Module:** `src/thunderstorm/future/predict.py`
**Tests:** `tests/test_predict_module.py` (`11` new tests)
**Protected files untouched:** `data/raw/`, `reports/baseline_lr_metrics.json`, `reports/baseline_lr_predictions.csv` (`20-10-2026 06:55 PM`)

> [!IMPORTANT]
> **Research Prototype Disclaimer:** `predict.py` runs exported research-prototype pipelines
> trained on historical NOAA GHCNh data for station **INMU0020507 (Ahmedabad Airport, VAAH)**.
> Outputs predict 1-hour-ahead (`t + 1 h`) thunderstorm occurrence using METAR `TS*` labels not
> yet independently validated against IMD or lightning network data. **NOT operationally
> validated for real-world weather forecasting.**

---

## 1. Module Design (`src/thunderstorm/future/predict.py`)

Provides an end-to-end, leakage-free inference entry point `predict_next_hour(...)` without refitting any imputer, scaler, or classifier:

- **Artifact loading (`load_exported_model`, `load_all_exported_models`):** Loads exported `models/v2_*.joblib` pipelines and `models/v2_*_metadata.json` files (Logistic Regression, Random Forest, Linear SVM, XGBoost).
- **Strict input validation (`_validate_raw_history`, `PredictionInputError`):**
  - Rejects empty DataFrames, missing `timestamp` column, or unparseable timestamps.
  - Requires all 6 Option A meteorological columns (`temperature_c`, `dew_point_c`, `humidity_pct`, `pressure_hpa`, `wind_speed_kmh`, `wind_direction_deg`) plus a weather/thunder indicator (`present_weather`, `weather_code`, or `thunder` — rain columns are never accepted as proxy).
  - Enforces plausible sensor bounds from `config.VALID_RANGES` (raises explicit `PredictionInputError` instead of silently clipping/editing invalid inputs).
  - Slices strictly `<= issue_time` (never uses observations from hours after `issue_time`).
  - Requires at least **7 consecutive hourly rows (`t - 6 h` through `t`)** on the regular hourly grid with non-null thunder state and non-null meteorological readings at required lag offsets (`t`, `t-1h`, `t-3h`, `t-6h`). Unobserved hours remain `NaN` and raise clear errors if inside the lag window.
- **Exact training-parity feature engineering (`prepare_inference_features`):** Reuses `analysis.hourly_regular`, `assert_regular_hourly_index`, `add_lag_and_trend_features`, `add_cyclical_time_features`, `add_issue_time_thunder_features` (`cap_hours=168`), and `assert_no_target_leakage(..., allow_issue_time_thunder=True)`. Note: `hours_since_last_thunder` equals full-history values identically whenever a storm occurred inside the supplied window or `>= 168 h` ago (supplying `>= 174` hours guarantees exact full-history parity at any timestamp).
- **Zero-leakage single-hour SHAP (`compute_single_hour_shap`):** Computes top-8 SHAP contributors from the loaded pipeline (`TreeExplainer` for RF/XGBoost; `LinearExplainer` centered at zero mean in `StandardScaler` space for Logistic Regression and inner `LinearSVC` margin approximation), with graceful fallback `{ "available": False, ... }` if `shap` is missing or an estimator structure is unsupported.
- **Structured return dictionary:** Includes `issue_time`, `predicted_target_hour` (`t + 1 h`), `forecast_horizon` (`"1h ahead (t + 1h)"`), `persistence_baseline` (`prior_hour_thunder`, `alert`: `"yes"`/`"no"`), per-model `probability`, `alerts` across all three 2024 validation thresholds (`max_f1`, `recall_ge70`, `precision_ge50`), `shap_top_drivers`, and `research_disclaimer`.

---

## 2. Verified Parity Output on Historical Test Windows

Tested in `tests/test_predict_module.py::TestPredictParityAndStructure::test_parity_with_saved_test_predictions` on three held-out test timestamps (`2025-05-05 20:00:00`, `2025-07-06 16:00:00`, `2026-06-02 03:00:00`) using an 8-day (`192`-hour) GHCNh window ending at `issue_time`:
- **Persistence** and all **4 ML models** matched `reports/model_comparison_predictions/*.csv` (`y_prob` within `<= 1e-4` rounding and exact `y_pred` binary match).

Example observed run at `issue_time = 2026-06-02 03:00:00` (`predicted_target_hour = 2026-06-02 04:00:00`, 2026 monsoon storm):
- **Persistence:** `prior_hour_thunder = 1`, alert = `"yes"`
- **Logistic Regression:** `prob = 0.988555` (alerts: `yes`/`yes`/`yes`), top SHAP: `thunder_now (+4.5307)`
- **Random Forest:** `prob = 0.832984` (alerts: `yes`/`yes`/`yes`), top SHAP: `hours_since_last_thunder (+0.2298)`, `thunder_now (+0.1854)`
- **SVM (Linear):** `prob = 0.318983` (alerts: `yes`/`yes`/`yes`), top SHAP: `thunder_now (+1.2497)`
- **XGBoost:** `prob = 0.856780` (alerts: `yes`/`yes`/`yes`), top SHAP: `hours_since_last_thunder (+2.8655)`, `thunder_now (+1.6986)`

---

## 3. Pytest Results (Observed)

```
.venv\Scripts\python.exe -m pytest tests -v --tb=short
============================= test session starts =============================
platform win32 -- Python 3.14.3, pytest-9.1.1, pluggy-1.7.0 -- D:\thunderstorm_project\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: D:\thunderstorm_project
plugins: anyio-4.15.1
collecting ... collected 161 items
...
============================= 161 passed in 11.78s =============================
```

- `150` prior tests + **`11` new tests** in `tests/test_predict_module.py` (`TestPredictInputValidation`: `7` tests; `TestPredictParityAndStructure`: `4` tests covering minimum 7-row window + 3 real historical parity timestamps).
