# Fix Step 4 — Hygiene, Viva Q&A Update & Manual Validation Prep Summary

**Date:** 2026-12-07
**Protected files untouched:** `reports/baseline_lr_metrics.json`, `reports/baseline_lr_predictions.csv` (`20-10-2026 06:55 PM`)
**Primary raw station files intact:** `data/raw/ahmedabad_vaah_ghcnh_hourly.csv` + `GHCNh_INMU0020507_2020.psv` through `GHCNh_INMU0020507_2026.psv`

---

## 1. Updates to `docs/viva_qa_notes.md`

Rewrote and expanded `docs/viva_qa_notes.md` (17 focused defense Q&As) so every number and scientific interpretation aligns with the current verified pipeline outputs:
- **(a) Option A & full 2026 coverage:** Explains excluding `visibility_m` and its 6 derived columns (`53 -> 46` features) due to 67–97 % missingness in NOAA GHCNh from April–October 2026, restoring test coverage through **`2026-10-18`** (`12,224` test rows, **`199` positive hours**, **`67` contiguous storm spells**, including `108` positives in 2026).
- **(b) ML vs. 1-hour persistence baseline:** Incorporates exact metrics from `reports/step3_persistence_ci_events.json` and `reports/model_comparison_metrics.json`:
  - Persistence (`thunder[t]`): Hour `P=0.6650`, `R=0.6583`, **`F1=0.6616`**, Event **`F1=0.6818`** (`45/67` spells, `20` false-alarm episodes, `mean offset = +0.96 h`).
  - Best ML (Random Forest): Hour `P=0.3256`, `R=0.2111`, **`F1=0.2561`**, **`PR-AUC=0.2396`**, Event `F1=0.3020` (`20/67` spells, `Onset Hit Rate = 0.0746`).
  - Explains honestly why persistence dominates overall F1 (storms average `2.97 h` per spell while ML models exclude `thunder[t]` via `assert_no_target_leakage`), whereas persistence struggles at storm onset (`4.5%` edge-case onset hit rate vs. RF `7.5%`).
- **(c) Wide 95% block-bootstrap CIs:** Documents why 1,000-replicate block bootstrap across `625` event-preserving calendar-day clusters yields wide overlapping CIs across the 4 ML models (e.g., RF Hour `F1 = 0.256 [0.154, 0.361]`, `PR-AUC = 0.240 [0.138, 0.354]`; XGB `F1 = 0.222 [0.117, 0.331]`), reflecting only `67` independent storm spells.
- **(d) Positive-hit & validation disclaimer:** Explicitly states that a positive hit means correctly predicting thunder occurrence in the next hour (`t + 1 h`), and that METAR-derived `TS*` labels are **not yet independently validated against IMD or lightning network data**.

---

## 2. `data/raw/` Duplicate Cleanup & `requirements.txt` Export

### `data/raw/` cleanup
- Inspected `data/raw/` and found one duplicate backup archive: `ahmedabad_vaah_ghcnh_hourly.csv.bak` (`15,907,120` bytes, `13-10-2026 03:47 AM`).
- Verified byte-for-byte identical SHA-256 hash against `ahmedabad_vaah_ghcnh_hourly.csv` (`49E15BE6397A46E6C168E4BE40EAE8B242682DBF622E911E8B8A92BF5A77A134`) before deleting `ahmedabad_vaah_ghcnh_hourly.csv.bak`.
- Confirmed all primary raw files remain intact in `data/raw/`:
  - `ahmedabad_vaah_ghcnh_hourly.csv` (`15,907,120` bytes)
  - `GHCNh_INMU0020507_2020.psv` through `GHCNh_INMU0020507_2026.psv` (all 7 annual station files)

### `requirements.txt` exact pins
Exported all exact installed packages from `.venv` (`pip freeze`, Python `3.14.3` on Windows) into `requirements.txt`, including:
- `scikit-learn==1.9.1`
- `xgboost==3.4.1`
- `shap==0.54.1`
- `streamlit==1.66.0`
- `pytest==9.1.1`
- `pandas==3.0.6`
- `numpy==2.4.6`
- `matplotlib==3.10.9`

---

## 3. Manual Label-Validation Spot-Check Helper & Guide

Created an honest manual verification workflow without fabricating any external IMD or lightning records:
- **Script:** `scripts/sample_events_for_spot_check.py`
  - Deterministically (`random_state=42`) samples `40` real test rows (`10` per category) into `reports/label_validation_spot_check_sample.csv`:
    - `confirmed_ts_rf_hit` (`10` rows)
    - `confirmed_ts_rf_miss` (`10` rows)
    - `false_alarm_no_ts` (`10` rows)
    - `rain_without_ts_negative` (`10` rows)
  - Includes real `origin_timestamp_ist`, `target_timestamp_ist` (`t + 1 h`), `target_present_weather`, `origin_present_weather`, `rf_y_pred`, `rf_y_prob`, `persistence_y_pred`, and basic origin meteorology.
  - Leaves `imd_bulletin_match`, `lightning_network_match`, `reviewer_verdict`, and `notes` strictly blank (`""`) for manual researcher completion.
- **Guide:** `docs/manual_label_validation_guide.md`
  - Step-by-step protocol for inspecting `VCTS` vs. `TS`/`TSRA`, checking squalls (`SQ`) or rain (`RA`) false alarms against IMD station logs / lightning archives, and reporting honest sample agreement rates.

---

## 4. Verified Metrics & Pytest Results

### Key Verified JSON Metrics (`reports/step3_persistence_ci_events.json` & `reports/model_comparison_metrics.json`)
- **Test split:** `2025-01-01 01:00:00` to `2026-10-18 08:00:00` (`12,224` rows, `199` positive hours, `67` true storm spells, `625` bootstrap clusters)
- **Persistence:** Hour `F1 = 0.6616` (`[0.5942, 0.7098]`), Event `F1 = 0.6818` (`[0.5564, 0.7679]`), `OnsetR = 0.0448` (`[0.0000, 0.1023]`), `PR-AUC = N/A`
- **Random Forest:** Hour `F1 = 0.2561` (`[0.1544, 0.3614]`), `PR-AUC = 0.2396` (`[0.1381, 0.3538]`), Event `F1 = 0.3020` (`[0.1963, 0.3960]`), `OnsetR = 0.0746` (`[0.0137, 0.1588]`)
- **XGBoost:** Hour `F1 = 0.2222` (`[0.1172, 0.3308]`), `PR-AUC = 0.1959` (`[0.1170, 0.2911]`), Event `F1 = 0.2936` (`[0.1739, 0.4037]`)
- **SVM (Linear):** Hour `F1 = 0.2090` (`[0.1264, 0.2941]`), `PR-AUC = 0.1992` CSV / `0.1994` JSON, Event `F1 = 0.3364` (`[0.2299, 0.4529]`)
- **Logistic Regression:** Hour `F1 = 0.1962` (`[0.1137, 0.2821]`), `PR-AUC = 0.1996` CSV / `0.1997` JSON, Event `F1 = 0.3462` (`[0.2198, 0.4737]`)
- **Naïve (all-negative):** Hour `F1 = 0.0000`, `PR-AUC = 0.0163` (`[0.0113, 0.0216]`)

### Pytest Suite
```
.venv\Scripts\python.exe -m pytest tests -v --tb=short
============================= 131 passed in 6.00s =============================
```
- `126` prior tests + `5` new tests in `tests/test_spot_check_and_hygiene.py` (`TestHygieneAndRequirements`, `TestSpotCheckSampler`).

---

## 5. Saved / Updated Files

| File | Change |
|---|---|
| `docs/viva_qa_notes.md` | Updated all answers to Option A, persistence, bootstrap CIs, and hit/validation caveats |
| `data/raw/ahmedabad_vaah_ghcnh_hourly.csv.bak` | Removed duplicate `.bak` (verified identical SHA-256 first) |
| `requirements.txt` | Exported exact `.venv` pins (`scikit-learn==1.9.1`, `xgboost==3.4.1`, `shap==0.54.1`, `streamlit==1.66.0`, `pytest==9.1.1`, etc.) |
| `scripts/sample_events_for_spot_check.py` | Created deterministic stratified spot-check sampler (blank external columns) |
| `reports/label_validation_spot_check_sample.csv` | Generated 40-row spot-check CSV (`10` rows × 4 categories) |
| `docs/manual_label_validation_guide.md` | Created plain-English IMD/lightning spot-check protocol |
| `tests/test_spot_check_and_hygiene.py` | Added 5 tests for `.bak` absence, `requirements.txt` pins, and spot-check integrity |
| `reports/fix_step4_hygiene_viva_summary.md` | This summary |
