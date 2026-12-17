# Project Status Report

**Title:** Machine Learning-Based Short-Term Thunderstorm Occurrence Forecasting  
**Institution:** M.Tech Research Project  
**Station:** `INMU0020507` — Sardar Vallabhbhai Patel International Airport (`VAAH`), Ahmedabad, India  
**Status Updated:** `2026-12-07` (**Model v2 + Option A Audit + Persistence/CI/Events + Exported `joblib` + Inference & Dashboard Predict Tab Complete**)

> [!IMPORTANT]
> **RESEARCH PROTOTYPE ONLY — NOT OPERATIONALLY VALIDATED.**
> Positive hits forecast 1-hour-ahead (`t + 1 h`) thunderstorm occurrence using METAR
> `present_weather` (`TS*`) candidate labels not yet independently validated against IMD or
> lightning network data. Never use for aviation or operational weather warnings.

---

## 1. Dataset & Data Quality

| Field | Value |
|---|---|
| **Source** | NOAA NCEI GHCNh (`7` annual `.psv` files for `INMU0020507`, `2020–2026`) |
| **Primary processed file** | `data/processed/ghcnh_psv_2020_2026_hourly.csv` (`58,618` rows; IST) |
| **Regular hourly grid** | `59,573` rows (`2020-01-01` to `2026-10-18`): `667` positive, `57,950` negative, `956` unknown target hours |
| **Unobserved / rain policy** | Unobserved hours stay `NaN` (never `0`); rain codes (`RA`, `DZ`, `SH`) never used as target |
| **Excluded columns** | `precipitation_mm` (`99.07%` null), `wind_gust_kmh` (`97.31%` null), and **`visibility_m`** (Option A: `67–97%` null in Apr–Oct 2026) |
| **Clean rows after `dropna()`** | **`46,046`** (`13,527` dropped, `~22.7%`) |
| **Raw data** | Preserved intact in `data/raw/` (duplicate `.bak` removed after SHA-256 verification) |

---

## 2. Chronological Splits & Model Progression

| Split | Period | Rows | Positive Hours | Contiguous Spells (`quiet_hours=3h`) |
|---|---|---:|---:|---:|
| **Train** | `2020-01-01` – `2023-12-31` | `26,855` | `324` (`81.9:1`) | — |
| **Validation** | `2024-01-01` – `2024-12-31` | `6,965` | `76` (`90.6:1`) | — |
| **Test** | `2025-01-01` – `2026-10-18` (`6h` gap) | `12,224` | `199` (`91` in 2025; `108` in 2026) | `67` |

- **Preserved Original Baseline:** `reports/baseline_lr_metrics.json` & `reports/baseline_lr_predictions.csv` (`20-10-2026`) kept untouched.
- **Option A v1 (`46` features):** Excluded `visibility_m` (`6` base met vars × `7` + `4` cyclical time); archived under `reports/option_a_v1_*`.
- **Model v2 (`50` features):** Added `4` issue-time thunder features strictly at `<= t` (`thunder_now`, `thunder_lag1h`, `thunder_lag3h`, `hours_since_last_thunder` capped at `168` h), allowed deliberately by `assert_no_target_leakage(..., allow_issue_time_thunder=True)`.

---

## 3. Verified Held-Out Test Comparison (`12,224` Hours, `199` Positives, `67` Spells)

*(Sources: `reports/v2_vs_v1_comparison.json`, `reports/model_comparison_metrics.json`, `reports/step3_persistence_ci_events.json`; 1,000-replicate block bootstrap across `625` event-preserving day clusters, `seed=42`.)*

| Model | Ver | Hour P | Hour R | Hour F1 `[95% CI]` | PR-AUC `[95% CI]` | Event F1 `[95% CI]` | Onset Hit Rate |
|---|---|---:|---:|---|---|---|---:|
| **Persistence** (`thunder[t]`) | Rule | `0.665` | `0.658` | **`0.662`** `[0.594, 0.710]` | N/A *(binary)* | **`0.682`** `[0.556, 0.768]` | `0.045` (`3/67`) |
| Logistic Regression | v1 (`46`) | `0.394` | `0.131` | `0.196` `[0.114, 0.282]` | `0.200` `[0.131, 0.293]` | `0.346` `[0.220, 0.474]` | `0.045` (`3/67`) |
| Logistic Regression | **v2** (`50`) | `0.663` | `0.553` | **`0.603`** `[0.534, 0.655]` | **`0.532`** `[0.439, 0.612]` | `0.638` `[0.500, 0.726]` | `0.045` (`3/67`) |
| Random Forest | v1 (`46`) | `0.326` | `0.211` | `0.256` `[0.154, 0.361]` | `0.240` `[0.138, 0.354]` | `0.302` `[0.196, 0.396]` | **`0.075`** (`5/67`) |
| **Random Forest** | **v2** (`50`) | `0.665` | `0.658` | **`0.662`** `[0.594, 0.710]` | **`0.543`** `[0.428, 0.642]` | **`0.682`** `[0.556, 0.768]` | `0.045` (`3/67`) |
| SVM (Linear) | v1 (`46`) | `0.406` | `0.141` | `0.209` `[0.126, 0.294]` | `0.199` `[0.129, 0.293]` | `0.336` `[0.230, 0.453]` | `0.045` (`3/67`) |
| SVM (Linear) | **v2** (`50`) | `0.641` | `0.538` | **`0.585`** `[0.503, 0.648]` | **`0.522`** `[0.432, 0.601]` | `0.607` `[0.477, 0.705]` | `0.060` (`4/67`) |
| XGBoost | v1 (`46`) | `0.422` | `0.151` | `0.222` `[0.117, 0.331]` | `0.196` `[0.117, 0.291]` | `0.294` `[0.174, 0.404]` | `0.060` (`4/67`) |
| XGBoost | **v2** (`50`) | `0.652` | `0.528` | **`0.583`** `[0.513, 0.638]` | **`0.522`** `[0.412, 0.615]` | `0.651` `[0.529, 0.735]` | `0.030` (`2/67`) |
| Naïve (all-negative) | — | `0.000` | `0.000` | `0.000` `[0.000, 0.000]` | `0.016` `[0.011, 0.022]` | `0.000` `[0.000, 0.000]` | `0.000` (`0/67`) |

- **Model v2 threshold tuning (Random Forest, `2024` val-selected):** `recall_ge70` (`thr=0.134`) achieves `R=0.764` (`152/199`) with `485` FA (`59%` reduction vs. v1's `1,187` FA). Pre-monsoon RF v2 `F1=0.667`; Monsoon `F1=0.663`.
- **SHAP drivers (Model v2, `reports/shap/`):** RF top = `hours_since_last_thunder` (`0.0147`), `thunder_now` (`0.0105`), `hour_sin` (`0.0073`), `pressure_hpa_lag3h` (`0.0064`); XGBoost top = `hour_sin` (`0.4006`), `hours_since_last_thunder` (`0.3306`), `pressure_hpa_lag3h` (`0.2981`).

---

## 4. Exported Models, Inference & Dashboard — COMPLETED

- **Exported pipelines (`models/`):** `v2_logistic_regression.joblib`, `v2_random_forest.joblib`, `v2_svm_linear.joblib`, `v2_xgboost.joblib` + `_metadata.json` + `v2_manifest.json` (`max_abs_diff = 0.0` vs. saved test CSVs).
- **1-h Inference API:** `src/thunderstorm/future/predict.py::predict_next_hour` (strict validation, `>= 7` hourly rows, no refitting, SHAP top drivers).
- **Streamlit Dashboard (`app/streamlit_app.py`):** **11 tabs** (`Overview`, `Missing values`, `Weather trends`, `Weather conditions`, `Pre-event profile`, `Model comparison`, `Threshold tuning`, `SHAP explanations`, `Label readiness`, `Quality report`, and `"🔮 Predict"` with dataset search, 4-anchor manual entry, CSV upload, and optional IEM live fetch).
- **Automated Tests:** **`168` passed, `0` failed** via `.venv\Scripts\python.exe -m pytest tests -v`.

---

## 5. Remaining Manual / Future Work

- [ ] Cross-check `reports/label_validation_spot_check_sample.csv` (`40` sampled rows) against IMD station logs / lightning archives (`docs/manual_label_validation_guide.md`).
- [ ] Explore a dedicated onset-initiation classifier (`thunder_now == 0` subset) + ERA5 upper-air CAPE/shear variables to surpass 1-hour persistence on storm initiation.
- [ ] Multi-station Gujarat airport evaluation and 3 h / 6 h forecast horizons.
