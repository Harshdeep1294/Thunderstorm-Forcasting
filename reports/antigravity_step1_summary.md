# Antigravity Step 1 — Project Inspection Summary

**Prepared by:** Antigravity (read-only inspection, no files modified)  
**Date:** 2026-11-27  
**Project:** Machine Learning-Based Short-Term Thunderstorm Forecasting — Ahmedabad Airport (VAAH)

---

## 1. How the Thunderstorm Label, Unknown Hours, and Rain Are Defined

### Thunderstorm target label — **CANDIDATE, NOT YET VALIDATED**

- The label is derived from the `present_weather` column in the processed hourly CSV. This column is built by `ghcnh.py` from NOAA GHCNh `.psv` files. It concatenates tokens from six raw METAR weather-code columns (`pres_wx_MW1–3` and `pres_wx_AW1–3`) plus any `TS` group found in the METAR remark text.
- An hour is flagged as a thunderstorm (`thunder = 1`) when `present_weather` contains any token that starts with `TS` — for example `TS:95`, `TS:17`, `TS:97`, `TS:92`, `TS:90`, `TS:96`, `TS:29`, or `TS(METAR)`.  
  The underlying WMO/NOAA codes captured are: **17** (dry thunder), **29** (thunder in preceding hour — via `TS:29` only), **90–92** (automated/METAR thunderstorm codes), **95–97** (thunder with precipitation).
- **640 hours** (1.10 % of observed study-period hours) are flagged positive; 243 separate spells.
- Rain codes are **never** used as a thunderstorm proxy. Only about 6 % of rain/drizzle hours also carry a `TS` token; ~73 % of thunder hours carry no rain token.

### Known labelling problems (documented in `docs/label_validation.md`, not yet fixed)

| # | Issue | Rough scale |
|---|---|---|
| P1 | WMO codes 29/91–94 ("thunder in the preceding hour, not now") and code 13 ("lightning, no thunder") are inconsistently included — `TS:29` is flagged but bare `29` / `91–94` are not | ~37–53 hours that might be mis-classified |
| P2 | MW vs AW origin of tokens is lost after merging; `TS:90` and `TS:92` mean different things in the two code tables | 104 flagged hours (all also carry another `TS:` token, so the 640-hour count is currently unaffected) |
| P3 | Blank `present_weather` is treated as "no thunder", which cannot distinguish "nothing to report" from "not reported" | 4,625 observed hours in the study period |
| P4 | A dormant code path (`THUNDER_WMO_CODES = {95, 96, 99}`) uses an Open-Meteo reduced set that would miss codes 17 and 97 — but it is never reached for GHCNh data | 0 hours affected currently |
| P6 | VCTS (vicinity thunderstorm) is included via the `TS(METAR)` branch; the 6 such hours all coincide with a proper `TS:` token so the count is unchanged | Decision pending |

**The label has not been cross-checked against IMD records or lightning data.** It is a candidate label suitable for a baseline experiment, not a validated ground truth.

### Unknown / unobserved hours

- A regular hourly grid is constructed with `asfreq("h")`. Hours that have no raw observation row at all become `NaN` rows — **9,848 NaN hours** on the 2020–2026 grid (mostly 2020, plus the 88-hour outage Aug–Sep 2025).
- These hours are **never assumed to be non-thunderstorm**. The `make_horizon_target` function propagates `NaN` through any forecast window that touches an unobserved hour (unless a positive event is already confirmed in the same window).
- 7.93 % of observed hours have a blank `present_weather` — these are counted as negatives (a known limitation, P3 above).

---

## 2. Timestamps, Splits, Lag Features — and Leakage Assessment

### Timestamps and hourly grid construction

- Raw NOAA data are in UTC. The pipeline converts to IST (+5:30) and floors to the hour (e.g., UTC 00:30 → IST 06:00). The row stamped `T` summarises observations from `[T, T+1 h)`.
- Sub-hourly observations in the same IST hour are merged by **median** of numeric columns and **set union** of weather tokens.
- `asfreq("h")` fills the full grid; missing-hour rows are NaN (not imputed).
- Duplicate timestamps in the raw file are kept and reported, not silently dropped; the hourly grid is duplicate-free after aggregation.

### Train / validation / test split

- Split is **chronological — no shuffling** ever. `chronological_split` sorts by timestamp before cutting.
- The split is **fraction-based** (70 % / 15 % / 15 % of rows after `dropna()`), not calendar-year-based. For the actual baseline run this produced:
  - Train: 2020-01-01 → 2024-04-29 (28,991 rows, 324 positives)
  - Val:   2024-04-29 → 2025-03-25 (6,207 rows, 76 positives)
  - Test:  2025-03-25 → 2026-05-27 (6,208 rows, 91 positives)
- A **6-hour gap** is enforced at both split boundaries to prevent target windows from one segment overlapping the next.

> [!IMPORTANT]
> **Split design concern (from `docs/baseline_evaluation_plan.md`):** The fraction-based split is not aligned to calendar years. The plan document recommends a calendar-year split instead (e.g., train = 2019 & 2021–2023, val = 2024, test = 2025–2026) so that each fold covers one full monsoon season. The current fraction split may cut a year in the middle, creating artificial monsoon-season imbalance between folds. This is a design issue, not an implementation bug.

### Lag and rolling features

- **53 features total:** 7 base met variables (temperature, dew point, humidity, pressure, wind speed, wind direction, visibility) × 7 (current + lag-1h + change-1h + lag-3h + change-3h + lag-6h + change-6h) = 49, plus 4 cyclical time features (hour_sin, hour_cos, month_sin, month_cos).
- Lags are computed with `DataFrame.shift(k)` **on the regular hourly grid** (guaranteed by `assert_regular_hourly_index` before feature engineering). This means `shift(1)` is exactly 1 hour earlier, never an arbitrary number of hours.
- Precipitation and wind gust are excluded (>97 % missing).
- The `StandardScaler` is fitted **only on the training split** and applied (`.transform()`) to validation and test.

### Leakage assessment

| Type | Status | Evidence |
|---|---|---|
| **Target leakage** (target column in features) | ✅ None — actively guarded | `assert_no_target_leakage` checks for `thunder_next_*` prefix; raises `ValueError` if present. Verified by test. |
| **Future data leakage in features** | ✅ None for lag/cyclical features | `shift(k)` looks backward. Test `test_features_at_time_t_do_not_change_when_the_future_changes` confirms features at row `t` are unaffected by any value after `t`. |
| **Preprocessing leakage (scaler)** | ✅ None | Scaler fitted on train only; test `test_scaler_fitted_only_on_training_data` confirms the two approaches produce different outputs. |
| **Split contamination** | ✅ None — 6 h gap enforced | Tests confirm train/val/test sets are disjoint and in strict time order. |
| **Target alignment** | ✅ Correct — 1 h ahead | `make_horizon_target(event, 1)`: target at `t` = 1 if thunder at `t+1`; 0 if `t+1` is observed and clear; NaN otherwise. Confirmed by alignment check in `run_baseline.py` and dedicated test. |
| **Descriptive-analysis leakage** (potential) | ⚠️ Noted but not fixed | `docs/baseline_evaluation_plan.md` explicitly flags: exploratory features (pre-storm profiles) were computed over all study years including the test period. These informed the choice of feature set. The plan asks for a recomputation on training years only before final model selection. |
| **Irregular-grid lag bug** (known limitation) | ⚠️ Documented, mitigated | If lags were applied to a frame with missing rows (not NaN rows), `shift(1)` would be the previous *row*, not the previous *hour*. Mitigated by `assert_regular_hourly_index` guard and the test that documents this known limitation. |

**Summary:** No concrete, active leakage exists in the current pipeline. One potential soft leakage exists: exploratory analysis was done on the full dataset (including test years) before choosing which features to include. This is flagged in the plan but not fixed.

---

## 3. What the Tests Verify — and Pass/Fail Results

### Test suite results

**Custom runner (`tests/run_tests.py`):** `45 passed, 0 failed`  
**Pytest (all test files):** `67 passed, 0 failed` in 11.15 s  

> The 22-test difference between the two runners is because `test_psv_ingestion.py` (22 tests) is only collected by pytest, not by the custom runner. The 10 baseline-integrity tests appear in both; total unique tests = 67.

### What each test file covers

| File | Tests (pytest) | Focus |
|---|---|---|
| `test_baseline_integrity.py` | 10 | No NaN in feature matrix after `dropna`; split disjointness; chronological order; target is 1 h ahead (not current); gap rows → NaN target → excluded; `assert_no_target_leakage` accepts clean list and rejects `thunder_next_*`; scaler fitted on train only; regular-grid guard accepts and rejects correctly |
| `test_leakage.py` | 7 | Lag features reference only past rows; features at `t` unchanged when future values change; truncated history gives same features; cyclical features depend only on timestamp; target looks into the future (so must not be a feature); guard rejects target-named columns; feature functions never create `thunder_next_*` columns |
| `test_missing_targets.py` | 8 | Fully-observed, event-free series → 0 (not NaN); unobserved hour in window → NaN (not 0); observed event wins over unobserved hour in same window; unobserved forecast-origin row does not change its own target; truncated end-of-series windows → NaN; entirely unobserved → all NaN; `label_readiness` counts correctly; `dropna` leaves no NaN |
| `test_smoke.py` | 2 | Target logic on hand-crafted series (including NaN propagation); real data loads, has no duplicate timestamps, and flags at least one thunderstorm hour |
| `test_split_chronological.py` | 6 | Train < val < test; gap respected; input order doesn't matter (always sorted internally); disjoint sets; large calendar gap stays chronological; known limitation: tiny input gives empty val/test |
| `test_timestamps.py` | 11 | Loader sorts and counts duplicates; loader drops unparseable timestamps; `interval_report` finds gaps; `hourly_regular` aggregates sub-hour obs and marks missing hours as NaN; 00:30-stamped event survives via `hourly_regular` path; `make_horizon_target` rejects duplicates and non-datetime index; target is row-order-independent; known limitation: off-hour input silently dropped; regular-index guard (all four bad cases); lag is time-correct on regular grid with NaN rows; known limitation: lags are row-based on irregular frames |
| `test_psv_ingestion.py` | 22 | Schema/column completeness; no duplicate timestamps; IST conversion; obs_count ≥ 1; station ID in data_source; 2020 coverage (>1000 rows, all 12 months, ≥90 % monthly); TS codes survive into `present_weather`; two sub-hourly obs collapse to one hourly; wind direction 999 → NaN; impossible temperature blanked; IST offset correct; duplicate raw rows don't double-count; missing DATE column raises `GHCNhError`; empty file list raises; integration checks on real processed file (row count 50k–65k, all 7 years, non-negative obs_count, temperature in physical bounds, wind speed ≥ 0) |

### Missing packages

| Package | Status | Impact |
|---|---|---|
| `scikit-learn` | ✅ Installed | Required for `run_baseline.py` and scaler test |
| `xgboost` | ❌ **NOT installed** | `future/models.py` lists XGBoost as a planned model; it falls back gracefully (import in a try/except). No current test fails without it, but the XGBoost model **cannot be trained** until installed. |
| `shap` | ❌ **NOT installed** | Mentioned in the roadmap for tree-model explanations. Not used yet; no test depends on it. |

---

## 4. Open Issues and Recommended Next Steps

1. **Validate the thunderstorm label** (highest priority): cross-check a sample of flagged hours against METAR text, IMD records, or a lightning-detection dataset. Document false-positive and false-negative rates.
2. **Decide on P1 codes** (WMO 29/91–94 and code 13): build separate `thunder_recent` and `lightning_only` indicator columns; run a sensitivity analysis before changing the main target.
3. **Switch to calendar-year splits**: align train/val/test to full years so each fold spans one complete monsoon season.
4. **Recompute exploratory feature-selection statistics on training years only** (soft leakage fix).
5. **Install xgboost** (`pip install xgboost`) and **shap** (`pip install shap`) when ready to train non-linear models.
6. **Threshold tuning**: select the classification threshold on the validation PR curve, then freeze it before touching the test set.
7. **Model persistence**: save the trained scaler and classifier as `.pkl` files so results are reproducible without retraining.

---

*No existing project files were modified in this inspection.*
