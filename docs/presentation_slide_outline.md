# Presentation Slide Outline — M.Tech Defense / Seminar

**Title:** Machine Learning-Based Short-Term Thunderstorm Forecasting for Ahmedabad Airport
**Suggested duration:** 20–25 minutes + Q&A

> [!IMPORTANT]
> Every number on these slides matches computed Model v2 (`50` features), Option A v1 (`46`
> features), Persistence, Bootstrap CI, and SHAP JSON/CSV reports (`reports/v2_vs_v1_comparison.json`,
> `reports/model_comparison_metrics.json`, `reports/step4_threshold_analysis.json`,
> `reports/step3_persistence_ci_events.json`, and `reports/shap/`).
> **Research Prototype Disclaimer:** A positive hit means predicting thunder in the next hour
> (`t + 1 h`) using METAR `TS*` labels not yet validated against IMD or lightning data. Not for operational use.

---

## Slide 1 — Title Slide
- Title, your name, supervisor name, institution, date
- Station: INMU0020507 — Sardar Vallabhbhai Patel International Airport (VAAH), Ahmedabad

---

## Slide 2 — Motivation (Why This Problem?)
- Thunderstorms cause severe aviation delays and weather hazards around Ahmedabad Airport.
- Global/regional NWP models have coarse spatial/temporal resolution for 1-hour airport nowcasting.
- Local interpretable ML using station METAR observations + causal recent storm state provides fast experimental 1-h probability guidance.

---

## Slide 3 — Research Objectives
1. Build a reproducible data pipeline (NOAA GHCNh, 2020–2026 IST) preserving `NaN` on unobserved hours
2. Audit and fix 2026 visibility missingness (**Option A**, `46` features)
3. Engineer issue-time thunder-state features (**Model v2**, `50` features, strictly `<= t`)
4. Evaluate against 1-hour persistence and Option A v1 on hour-level, spell-level, onset, and 95% block-bootstrap CIs
5. Explain decisions with SHAP and deploy exported `joblib` models in an 11-tab Streamlit dashboard

---

## Slide 4 — Data Overview & Label Integrity
- Station: `INMU0020507` (VAAH), `2020-01-01` to `2026-10-18` (IST)
- `59,573` hourly grid rows; `667` positive target hours (`thunder_next_1h`), `57,950` confirmed negative, `956` unknown
- **Strict rules:** Unknown/outage hours stay `NaN` (`never 0`); rain codes (`RA`, `DZ`, `SH`) excluded from target
- **Disclaimer:** METAR `TS*` labels are candidate labels not yet validated against IMD/lightning archives

---

## Slide 5 — 2026 `visibility_m` Audit (Why Option A Was Needed)
- Audit finding (`reports/fix_step1_visibility_audit.md`): `visibility_m` drops to **67–97 % missing** in Apr–Oct 2026 (reporting/CAVOK change), causing `dropna()` to wipe out 2026 monsoon test data (`2026-05-27` end, `91` positives).
- **Option A fix:** Excluding `visibility_m` (`53 -> 46` features) retains `46,046` rows overall and restores full 2026 monsoon coverage (`12,224` test rows through `2026-10-18`, **`199` positive hours**, **`67` storm spells**).

---

## Slide 6 — Feature Progression: Option A v1 (`46`) → Model v2 (`50`)
- **Option A v1 (`46` features):** `6` base meteorological sensors (no `visibility_m`) × `7` (`t`, lag `1/3/6 h`, change `1/3/6 h`) + `4` cyclical time features (`hour_sin/cos`, `month_sin/cos`).
- **Model v2 (`50` features):** Adds `4` causal issue-time thunder features known at `<= t`:
  `thunder_now`, `thunder_lag1h`, `thunder_lag3h`, `hours_since_last_thunder` (capped at `168` h).
- **Leakage guard:** `assert_no_target_leakage` explicitly allows these 4 `<= t` features while blocking `thunder_next_*`, `target_*`, raw `thunder`, and `present_weather`. Imputers/scalers fit strictly on training data.

---

## Slide 7 — Chronological Split (Zero Split Leakage)
```
2020        2021        2022        2023        2024        2025        2026-10
|___________|___________|___________|___________|___________|______________|
|<==== TRAIN (26,855 rows, 324 pos) ====>| GAP | VAL (6,965, 76 pos) | GAP |<== TEST (12,224 rows, 199 pos / 67 spells) ==>|
```
- `6`-hour boundary gap prevents lag leakage across splits.
- Thresholds selected **strictly on 2024 validation**; test evaluated once (`random_state=42`).

---

## Slide 8 — Models & Baselines Evaluated
- **Persistence (`thunder[t]`):** Predicts storm at `t + 1 h` iff prior hour `t` had thunder
- **Logistic Regression** (`StandardScaler` + balanced), **Random Forest** (`300` trees, balanced), **Linear SVM** (`LinearSVC` + isotonic calibration), **XGBoost** (`hist`, `scale_pos_weight=81.9`), and **Naïve (all-negative)**

---

## Slide 9 — Hour-Level Results: Persistence vs. v1 vs. v2
*(Source: `reports/v2_vs_v1_comparison.json` — `max_f1` threshold, 95% CI across 625 day blocks)*

| Model | v1 (`46`) F1 `[CI]` | **v2 (`50`) F1 `[CI]`** | v1 PR-AUC | **v2 PR-AUC `[CI]`** | v2 FA / Miss |
|---|---|---|---|---|---|
| **Persistence** (`thunder[t]`) | — | **`0.662`** `[0.594, 0.710]` | N/A | N/A *(binary)* | `66` / `68` |
| Logistic Regression | `0.196` `[0.114, 0.282]` | **`0.603`** `[0.534, 0.655]` | `0.200` | **`0.532`** `[0.439, 0.612]` | `56` / `89` |
| **Random Forest** | `0.256` `[0.154, 0.361]` | **`0.662`** `[0.594, 0.710]` | `0.240` | **`0.543`** `[0.428, 0.642]` | `66` / `68` |
| SVM (Linear) | `0.209` `[0.126, 0.294]` | **`0.585`** `[0.503, 0.648]` | `0.199` | **`0.522`** `[0.432, 0.601]` | `60` / `92` |
| XGBoost | `0.222` `[0.117, 0.331]` | **`0.583`** `[0.513, 0.638]` | `0.196` | **`0.522`** `[0.412, 0.615]` | `56` / `94` |

**Key takeaway:** Model v2 raises `PR-AUC` by ~`+0.30` across all classifiers, and **RF v2 ties 1-h persistence (`F1 = 0.662`)** while adding calibrated probabilities.

---

## Slide 10 — Event-Level Performance (`67` Spells) & Onset Trade-off
*(Source: `reports/step3_persistence_ci_events.json`, `quiet_hours=3h`, strict overlap)*

| Model (v2 except Persistence/v1) | Event Prec | Event Recall (`Hits/67`) | Event F1 `[95% CI]` | Onset Hit Rate | FA Ep |
|---|---|---|---|---|---|
| Persistence (`thunder[t]`) | `0.692` | `0.672` (`45/67`) | **`0.682`** `[0.556, 0.768]` | `0.045` (`3/67`) | `20` |
| Random Forest v2 | `0.692` | `0.672` (`45/67`) | **`0.682`** `[0.556, 0.768]` | `0.045` (`3/67`) | `20` |
| XGBoost v2 | `0.677` | `0.627` (`42/67`) | `0.651` `[0.529, 0.735]` | `0.030` (`2/67`) | `20` |
| Logistic Regression v2 | `0.667` | `0.612` (`41/67`) | `0.638` `[0.500, 0.726]` | `0.045` (`3/67`) | `21` |
| SVM (Linear) v2 | `0.635` | `0.582` (`39/67`) | `0.607` `[0.477, 0.705]` | `0.060` (`4/67`) | `23` |
| *(For comparison: RF v1 sensor-only)* | `0.306` | `0.299` (`20/67`) | `0.302` `[0.196, 0.396]` | **`0.075`** (`5/67`) | `50` |

**Insight:** High `max_f1` thresholds (`0.501` RF v2) optimize storm continuation (`thunder_now=1`) and sacrifice weak onset precursors (`thunder_now=0`).

---

## Slide 11 — Model v2 Threshold Operating Points & Seasons (Random Forest)
*(Source: `reports/step4_threshold_analysis.json`)*

| Criterion (Val threshold) | Test Precision | Test Recall | Test F1 | False Alarms |
|---|---|---|---|---|
| `max_f1` (`0.501`) | `0.665` | `0.658` | **`0.662`** | `66` |
| `recall_ge70` (`0.134`) | `0.239` | **`0.764`** (`152/199`) | `0.364` | `485` *(59% fewer FA than v1!)* |
| `precision_ge50` (`0.312`) | `0.629` | `0.673` (`134/199`) | `0.651` | `79` |

**Seasonal RF v2 (`max_f1`):** Pre-monsoon (`33` pos): `F1=0.667` (`11` FA); Monsoon (`164` pos): `F1=0.663` (`54` FA); Winter (`0` pos, `0` FA); Post-monsoon (`2` pos, `1` FA).

---

## Slide 12 — Model v2 SHAP Global Feature Drivers
*(Source: `reports/shap/global_importance_all_models.csv` & `global_importance_*.json`)*
- **Random Forest top 5:** `hours_since_last_thunder` (`0.0147`), `thunder_now` (`0.0105`), `hour_sin` (`0.0073`), `pressure_hpa_lag3h` (`0.0064`), `dew_point_c_lag1h` (`0.0050`).
- **XGBoost top 5:** `hour_sin` (`0.4006`), `hours_since_last_thunder` (`0.3306`), `pressure_hpa_lag3h` (`0.2981`), `pressure_hpa_lag1h` (`0.2330`), `humidity_pct_chg6h` (`0.2285`).
- **Takeaway:** Trees combine issue-time storm persistence with diurnal timing (`hour_sin`), barometric pressure tendency (`pressure_hpa_lag3h`), and moisture buildup (`humidity_pct_chg6h`, `dew_point_c_lag1h`).

---

## Slide 13 — Single-Hour SHAP Example (2025-05-05 19:00 IST, XGBoost v2)
*(Source: `reports/shap/examples_xgboost.json` — `correct_hit`, prob `0.9698` >= thr `0.5578`)*

| Feature | Measured Value | XGBoost v2 SHAP Contribution |
|---|---|---|
| `thunder_now` | `1.0` (active storm at t) | `+3.5244` (↑ storm) |
| `hours_since_last_thunder` | `0.0` h | `+3.3777` (↑ storm) |
| `temperature_c_chg1h` | `−8.0 °C` (strong 1-h cooling) | `+0.5587` (↑ storm) |
| `temperature_c_chg3h` | `−10.5 °C` (cold pool) | `+0.4764` (↑ storm) |
| `wind_speed_kmh` | `32.4 km/h` | `+0.3423` (↑ storm) |

---

## Slide 14 — Exported Models, `predict.py` & Live Dashboard Demo
- Exported `models/v2_*.joblib` pipelines + metadata JSONs (`max_diff = 0.0` vs. saved test CSVs)
- Leakage-checked inference API: `src/thunderstorm/future/predict.py::predict_next_hour`
- Live demo (`streamlit run app/streamlit_app.py`, 11 tabs) showing the new **"🔮 Predict"** tab (Dataset Search, Manual 4-Anchor Entry, CSV Upload, Optional Live IEM Fetch) with SHAP waterfall bars

---

## Slide 15 — Honest Limitations
1. **Single station** (VAAH) — cannot generalise without multi-station data
2. **METAR `TS*` labels not yet validated** against IMD/lightning records (spot-check guide & 40-row template ready)
3. **Does not beat persistence on `max_f1`:** RF v2 ties persistence (`0.662`); onset prediction (`thunder_now=0`) stays low (`4.5%`–`7.5%`)
4. **Wide 95% bootstrap CIs** — `67` test storm spells over 2025–2026
5. **Surface sensors only** — lacks upper-air CAPE, radar, and satellite data

---

## Slide 16 — Conclusions & Future Work
- Reproducible Model v2 pipeline, serialized `joblib` models, `predict.py`, 11-tab Streamlit app, and **`168` passing pytest checks**
- Future work: external IMD/lightning label validation (`reports/label_validation_spot_check_sample.csv`), dedicated onset-only classifier (`thunder_now=0`), ERA5 CAPE/shear variables, and 3 h / 6 h horizons

---

## Slide 17 — Thank You / Questions
- Contact, supervisor acknowledgements, workspace `D:\thunderstorm_project\`
