# M.Tech Research Report — Draft Outline

**Title:** Machine Learning-Based Short-Term Thunderstorm Forecasting for Ahmedabad Airport
**Degree:** M.Tech (Meteorology / Atmospheric Sciences / related)
**Station:** INMU0020507 — Ahmedabad Airport (VAAH), Gujarat, India
**Data source:** NOAA Global Historical Climatology Network – Hourly (GHCNh), 2020–2026
**Label source:** METAR `present_weather` codes (`TS*` = thunderstorm; candidate only)

> [!IMPORTANT]
> This is an **M.Tech research prototype — NOT operationally validated** for real-world weather
> forecasting or aviation decisions.
> All numbers quoted in this outline come strictly from computed JSON/CSV reports in `reports/`
> and `reports/shap/`. Never fabricate or alter metrics.

---

## Chapter 1 — Introduction

### 1.1 Motivation
- Thunderstorms are hazardous to aviation, agriculture, and infrastructure around Ahmedabad.
- Numerical Weather Prediction (NWP) models have coarse spatial/temporal resolution; short-lead local alerts can supplement them.
- Machine learning methods can learn non-linear patterns from historical surface observations without requiring full NWP runs.

### 1.2 Objectives
1. Build a reproducible data pipeline for NOAA GHCNh hourly weather observations at VAAH.
2. Define a defensible 1-hour-ahead thunderstorm target label (`thunder_next_1h`) from METAR `present_weather` codes (`TS*`), preserving unobserved hours as `NaN` and never treating rain as thunder.
3. Train, compare, and explain four ML classifiers (Logistic Regression, Random Forest, Linear SVM, XGBoost) against naïve and 1-hour persistence (`thunder[t]`) baselines on a strict chronological test split (`2025-01-01` to `2026-10-18`).
4. Quantify both hour-level and contiguous storm-spell event-level performance (including onset detection and 95% block-bootstrap confidence intervals).
5. Compare pure surface meteorology (**Option A v1**, `46` features) against issue-time thunder-aware **Model v2** (`50` features), export reproducible `joblib` pipelines (`models/`), and build a 1-hour-ahead inference module (`predict.py`) and interactive Streamlit dashboard (`app/streamlit_app.py`).

### 1.3 Scope and limitations (state clearly)
- Single station (INMU0020507 / VAAH); results are not generalisable without retraining.
- Labels are METAR-only (`TS*` candidate); **not yet independently validated against IMD or lightning network data**.
- 1-hour forecast horizon (`t + 1 h`) only; a positive hit means correctly predicting thunder in the next hour (`t + 1 h`).
- Surface observations only; no upper-air (CAPE), radar, or satellite inputs.

---

## Chapter 2 — Data and Study Area

### 2.1 Study area
- Ahmedabad Airport (VAAH / INMU0020507), 23.07°N 72.63°E, elevation ~55 m.
- Semi-arid Gujarat; thunderstorm activity concentrated in Monsoon (Jun–Sep) and Pre-monsoon (Mar–May).

### 2.2 Dataset
- **Source:** NOAA GHCNh annual PSV files for station `INMU0020507`.
- **Period:** `2020-01-01` to `2026-10-18` (IST; `58,618` processed rows; `59,573` on regular hourly grid).
- **Columns used (Option A & Model v2):** `temperature_c`, `dew_point_c`, `humidity_pct`, `pressure_hpa`, `wind_speed_kmh`, `wind_direction_deg`; `present_weather` used solely to derive the target label and (in Model v2) causal `<= t` issue-time thunder history.
- **Excluded:** `precipitation_mm` (`99.07%` missing), `wind_gust_kmh` (`97.31%` missing), and `visibility_m` (excluded under Option A due to 67–97 % missingness in Apr–Oct 2026).

### 2.3 Thunderstorm label
- **Positive (`1`):** `present_weather` contains any `TS*` code (`TS`, `TSRA`, `TSGR`, `TSSH`, `TSSN`, `FZTS`).
- **Negative (`0`):** observed hour with no `TS*` code.
- **Unknown (`NaN`):** unobserved hour / missing target hour — **excluded**, never assumed negative (`0`).
- **Rain exclusion:** Rain codes (`RA`, `DZ`, `SH`) are **never** used as a thunderstorm proxy (`targets.assert_no_rain_as_target`).
- **Hit definition & disclaimer:** A positive hit means correctly predicting thunder occurrence in the **next hour (`t + 1 h`)**, using METAR `TS*` labels **not yet independently validated against IMD or lightning network data**.
- **Target counts (full grid `59,573` rows):** `667` positive target hours, `57,950` confirmed negative hours, `956` unknown target hours.

### 2.4 Option A `visibility_m` Audit & Data Coverage Fix
- In the processed GHCNh data, `visibility_m` jumps from 0 % missing (Jan–Feb 2026) to 67–97 % missing from April–October 2026 (consistent with a METAR reporting/CAVOK shift around March 2026). Keeping `visibility_m` truncated the test set at `2026-05-27` (`91` positives, no 2026 monsoon).
- **Option A fix:** Excluding `visibility_m` and its 6 lag/change derivatives (`53 -> 46` features) retains **`46,046` rows** after `dropna()` (`13,527` dropped, `~22.7%`) and restores full 2026 monsoon coverage (`12,224` test rows through `2026-10-18`, `199` positive hours, `67` contiguous storm spells).

---

## Chapter 3 — Methodology

### 3.1 Chronological Train / Validation / Test Split (Zero Split Leakage)
| Split | Period | Rows | Positive hours | Contiguous Spells (`quiet_hours=3h`) |
|---|---|---|---|---|
| **Train** | `2020-01-01` – `2023-12-31` | `26,855` | `324` (`81.9:1`) | — |
| **Validation** | `2024-01-01` – `2024-12-31` | `6,965` | `76` (`90.6:1`) | — |
| **Test** | `2025-01-01` – `2026-10-18` | `12,224` | `199` (`60.4:1`) | `67` |

A `6`-hour buffer gap is enforced at each split boundary. Mean imputers and standard scalers are fitted strictly on Training (`2020–2023`).

### 3.2 Feature Engineering — Option A v1 (`46`) vs. Model v2 (`50`)
- **Option A v1 (`46` features):** `6` base surface variables × `7` (current + lags at `1, 3, 6 h` + changes over `1, 3, 6 h` = `42`) + `4` cyclical time features (`hour_sin`, `hour_cos`, `month_sin`, `month_cos`).
- **Model v2 (`50` features):** Keeps all `46` Option A features and adds **4 issue-time thunder-state features strictly known at `<= t`**:
  - `thunder_now` (`t`), `thunder_lag1h` (`t - 1 h`), `thunder_lag3h` (`t - 3 h`), and `hours_since_last_thunder` (capped at `168` h).
- **Leakage guard (`assert_no_target_leakage`):** Explicitly permits `ISSUE_TIME_THUNDER_FEATURES` when `allow_issue_time_thunder=True` (disabled when `False` for v1), while strictly banning `thunder_next_*`, `target_*`, raw `thunder`, and `present_weather`.

### 3.3 Classifiers & Baselines (`random_state=42`)
- **1-hour Persistence (`thunder[t]`):** Deterministic rule predicting storm at `t + 1 h` iff thunder occurred at `t`.
- **Logistic Regression:** `StandardScaler` + `class_weight='balanced'`, `max_iter=1000`.
- **Random Forest:** `300` trees, `max_features='sqrt'`, `min_samples_leaf=5`, `class_weight='balanced'`, `n_jobs=1`.
- **SVM (Linear):** `StandardScaler` + `LinearSVC(C=0.1, class_weight='balanced')` + 3-fold isotonic `CalibratedClassifierCV`.
- **XGBoost:** `300` trees, `tree_method='hist'`, `max_depth=6`, `lr=0.05`, `scale_pos_weight=81.9`, `n_jobs=1`.

### 3.4 Validation Threshold Tuning, Event Metrics & Block Bootstrap
- Thresholds (`max_f1`, `recall_ge70`, `precision_ge50`) chosen **strictly on `2024` validation PR curve**; test touched once.
- **Event-level metrics (`quiet_hours=3h`, strict overlap):** Groups positive hours separated by `<= 3` quiet hours (`67` spells) and measures `event_precision`, `event_recall`, `event_f1`, `onset_hit_rate` (exact first hour `s_start`), `false_alarm_episodes`, and `mean_detection_offset_hours`.
- **Uncertainty:** `1,000`-replicate block bootstrap (`seed=42`) resampling `625` event-preserving calendar-day clusters.

### 3.5 SHAP Explainability & Inference Packaging
- `TreeExplainer` (RF, XGBoost) and `LinearExplainer` (LR, inner `LinearSVC`) on Model v2 (`500` training background rows, `200` global test samples + updated single-hour examples under `reports/shap/`).
- Exported reproducible `joblib` pipelines (`models/v2_*.joblib`) and `src/thunderstorm/future/predict.py` inference module integrated into the 11-tab Streamlit dashboard (`app/streamlit_app.py`).

---

## Chapter 4 — Results and Discussion

### 4.1 Preserved Original Baseline
*(Source: `reports/baseline_lr_metrics.json` — preserved unmodified for provenance)*

### 4.2 Persistence vs. Option A v1 (`46` feat) vs. Model v2 (`50` feat)
*(Sources: `reports/v2_vs_v1_comparison.json`, `reports/model_comparison_metrics.json`, `reports/step3_persistence_ci_events.json`)*

**Hour-level comparison (`12,224` test hours, `199` positives, `max_f1` threshold, 95% block-bootstrap CIs):**

| Model | Ver | Precision | Recall | F1 `[95% CI]` | PR-AUC `[95% CI]` | FA | Missed |
|---|---|---|---|---|---|---|---|
| Persistence (`thunder[t]`) | Binary | `0.665` | `0.658` | **`0.662`** `[0.594, 0.710]` | N/A *(binary)* | `66` | `68` |
| Logistic Regression | v1 (`46`) | `0.394` | `0.131` | `0.196` `[0.114, 0.282]` | `0.200` `[0.131, 0.293]` | `40` | `173` |
| Logistic Regression | **v2** (`50`) | `0.663` | `0.553` | **`0.603`** `[0.534, 0.655]` | **`0.532`** `[0.439, 0.612]` | `56` | `89` |
| Random Forest | v1 (`46`) | `0.326` | `0.211` | `0.256` `[0.154, 0.361]` | `0.240` `[0.138, 0.354]` | `87` | `157` |
| **Random Forest** | **v2** (`50`) | `0.665` | `0.658` | **`0.662`** `[0.594, 0.710]` | **`0.543`** `[0.428, 0.642]` | `66` | `68` |
| SVM (Linear) | v1 (`46`) | `0.406` | `0.141` | `0.209` `[0.126, 0.294]` | `0.199` `[0.129, 0.293]` | `41` | `171` |
| SVM (Linear) | **v2** (`50`) | `0.641` | `0.538` | **`0.585`** `[0.503, 0.648]` | **`0.522`** `[0.432, 0.601]` | `60` | `92` |
| XGBoost | v1 (`46`) | `0.422` | `0.151` | `0.222` `[0.117, 0.331]` | `0.196` `[0.117, 0.291]` | `41` | `169` |
| XGBoost | **v2** (`50`) | `0.652` | `0.528` | **`0.583`** `[0.513, 0.638]` | **`0.522`** `[0.412, 0.615]` | `56` | `94` |
| Naïve (all-negative) | — | `0.000` | `0.000` | `0.000` `[0.000, 0.000]` | `0.016` `[0.011, 0.022]` | `0` | `199` |

**Event-level comparison (`67` contiguous storm spells, `quiet_hours=3h`, strict overlap):**

| Model | Ver | Event Prec | Event Recall (`Hits/67`) | Event F1 `[95% CI]` | Onset Hit Rate `[95% CI]` | FA Ep | Mean Offset |
|---|---|---|---|---|---|---|---|
| Persistence | Rule | `0.692` | `0.672` (`45/67`) | **`0.682`** `[0.556, 0.768]` | `0.045` (`3/67`) `[0.000, 0.102]` | `20` | `+0.96 h` |
| Logistic Regression | v2 | `0.667` | `0.612` (`41/67`) | `0.638` `[0.500, 0.726]` | `0.045` (`3/67`) `[0.000, 0.102]` | `21` | `+0.98 h` |
| Random Forest | v2 | `0.692` | `0.672` (`45/67`) | **`0.682`** `[0.556, 0.768]` | `0.045` (`3/67`) `[0.000, 0.102]` | `20` | `+0.96 h` |
| SVM (Linear) | v2 | `0.635` | `0.582` (`39/67`) | `0.607` `[0.477, 0.705]` | **`0.060`** (`4/67`) `[0.013, 0.127]` | `23` | `+1.13 h` |
| XGBoost | v2 | `0.677` | `0.627` (`42/67`) | `0.651` `[0.529, 0.735]` | `0.030` (`2/67`) `[0.000, 0.077]` | `20` | `+1.19 h` |
| *(Best onset ML: RF v1)* | v1 | `0.306` | `0.299` (`20/67`) | `0.302` `[0.196, 0.396]` | **`0.075`** (`5/67`) `[0.014, 0.159]` | `50` | `+1.30 h` |

### 4.3 Model v2 Threshold Tuning & Seasonal Breakdown (Random Forest)
*(Source: `reports/step4_threshold_analysis.json`)*
- `max_f1` (`val_thr=0.5013`): `P=0.6650, R=0.6583, F1=0.6616, FA=66, Missed=68`
- `recall_ge70` (`val_thr=0.1339`): `P=0.2386, R=0.7638` (`152/199` caught), `F1=0.3636, FA=485` — cuts false alarms by **59%** vs. RF v1 (`1,187` FA).
- `precision_ge50` (`val_thr=0.3124`): `P=0.6291, R=0.6734` (`134/199` caught), `F1=0.6505, FA=79`.
- **Seasonal (`max_f1`):** Pre-monsoon (`33` pos): `P=0.6667, R=0.6667, F1=0.6667, FA=11`; Monsoon (`164` pos): `P=0.6667, R=0.6585, F1=0.6626, FA=54`; Winter (`0` pos, `0` FA); Post-monsoon (`2` pos, `F1=0.5000`, `1` FA — too few events).

### 4.4 Model v2 SHAP Feature Importance (`reports/shap/`)
- **Random Forest top drivers:** `hours_since_last_thunder` (`0.0147`), `thunder_now` (`0.0105`), `hour_sin` (`0.0073`), `pressure_hpa_lag3h` (`0.0064`), `dew_point_c_lag1h` (`0.0050`).
- **XGBoost top drivers:** `hour_sin` (`0.4006`), `hours_since_last_thunder` (`0.3306`), `pressure_hpa_lag3h` (`0.2981`), `pressure_hpa_lag1h` (`0.2330`), `humidity_pct_chg6h` (`0.2285`).
- **Linear models (`LR` / `SVM`):** `month_cos`, `month_sin`, `hour_sin`, `hours_since_last_thunder`.

---

## Chapter 5 — Conclusions

### 5.1 Summary of findings
- A reproducible, leakage-free 1-h forecasting pipeline (`train_v2_pipeline.py`, `export_models.py`, `predict.py`, 11-tab Streamlit dashboard) was built and verified (`168` pytest checks passing).
- Excluding `visibility_m` (Option A) restored full 2026 monsoon test evaluation (`12,224` hours, `199` positives, `67` spells).
- Adding 4 issue-time thunder features (`50` features total in Model v2) boosted `PR-AUC` across all 4 classifiers from `0.196–0.240` (v1) to `0.522–0.543` (v2).
- **Key scientific insight:** At `max_f1`, Random Forest v2 ties 1-hour persistence (`F1 = 0.662`, `Event F1 = 0.682`) while delivering calibrated probabilities for threshold operating points (`recall_ge70` reaches `76.4%` recall with `485` FA), yet none of the models beat persistence on headline `max_f1`, and `thunder_now`-dominated thresholds reduce storm onset sensitivity (`4.5%` RF v2 vs. `7.5%` RF v1).

### 5.2 Limitations
1. Single station (INMU0020507); not generalisable without retraining.
2. METAR-only `TS*` labels are not yet independently validated against IMD or lightning network records (manual spot-check sample prepared at `reports/label_validation_spot_check_sample.csv`).
3. Surface observations only — no upper-air (CAPE/LI), radar, or satellite inputs.
4. `visibility_m` excluded due to 67–97 % missingness in Apr–Oct 2026; `~22.7%` of grid rows (`13,527 / 59,573`) remain excluded after lag/change `dropna()`.
5. Only `67` independent test spells yield wide 95% block-bootstrap confidence intervals across ML models.

### 5.3 Recommendations for future work
- Complete external label verification using `docs/manual_label_validation_guide.md` and IMD / lightning records.
- Train a dedicated **storm-initiation classifier** (`thunder_now == 0` subset) enriched with ERA5 CAPE/CIN/wind-shear so onset detection improves without losing continuation skill.
- Extend to multi-station Gujarat airports and 3 h / 6 h horizons.

---

## Appendix A — Key Source & Report Files

| Artifact | File |
|---|---|
| Raw data (untouched) | `data/raw/` |
| Processed dataset | `data/processed/ghcnh_psv_2020_2026_hourly.csv` |
| Exported Model v2 pipelines & metadata | `models/v2_*.joblib`, `models/v2_*_metadata.json`, `models/v2_manifest.json` |
| Inference module & dashboard | `src/thunderstorm/future/predict.py`, `app/streamlit_app.py` |
| Preserved original baseline | `reports/baseline_lr_metrics.json`, `reports/baseline_lr_predictions.csv` |
| Archived Option A v1 outputs | `reports/option_a_v1_metrics.json`, `reports/option_a_v1_persistence_ci_events.json` |
| Model v2 metrics, thresholds, events & CIs | `reports/model_comparison_metrics.json`, `reports/step4_threshold_analysis.json`, `reports/step3_persistence_ci_events.json`, `reports/v2_vs_v1_comparison.json` |
| Model v2 SHAP outputs | `reports/shap/global_importance_*.json`, `reports/shap/global_importance_all_models.csv`, `reports/shap/examples_*.json` |
| Spot-check sample & guides | `reports/label_validation_spot_check_sample.csv`, `docs/manual_label_validation_guide.md` |
