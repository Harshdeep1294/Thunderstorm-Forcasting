# Fix Step 5 — Final Consistency, Test & Packaging Check Summary

**Date:** 2026-12-07
**Protected files verified untouched:**
- `data/raw/` (`ahmedabad_vaah_ghcnh_hourly.csv` + `GHCNh_INMU0020507_2020.psv`–`2026.psv`; no `.bak` files)
- `reports/baseline_lr_metrics.json` (`3,204` bytes, `20-10-2026 06:55 PM`)
- `reports/baseline_lr_predictions.csv` (`197,990` bytes, `20-10-2026 06:55 PM`)

---

## 1. Consistency Fixes Applied Across App & Docs

Checked `app/streamlit_app.py`, `docs/mtech_report_outline.md`, and `docs/presentation_slide_outline.md` against the current Option A + Persistence/CI/Event + SHAP JSON/CSV artifacts (`reports/model_comparison_metrics.json`, `reports/step4_threshold_analysis.json`, `reports/step3_persistence_ci_events.json`, and `reports/shap/`), and resolved every stale pre-Option-A mismatch:

### A. `app/streamlit_app.py`
1. **Updated stale 91-positive / Jan–May caption (Tab 6 — Threshold tuning):** Replaced `"All 91 test-set positives fall in 2025 (2026 portion is Jan–May only)."` with `"Option A test split spans 2025-01-01 to 2026-10-18 (12,224 hours; 199 positive hours: 91 in 2025 and 108 in 2026)."`
2. **Removed hardcoded `max_value=53` SHAP slider (Tab 7 — SHAP explanations):** Set `max_value=max(5, len(shap_display))` dynamically (now matches the `46` Option A features).
3. **Updated single-hour SHAP header & timezone label (Tab 7):** Changed `"2025 Test Set"` to `"2025–2026 Test Set"` and fixed `"Timestamp (UTC)"` to `"Timestamp (IST)"` (matching the IST timestamps of `ghcnh_psv_2020_2026_hourly.csv`).
4. **Fixed pandas 3.0.6 `Styler.applymap` crash:** Replaced `df_ex.style.applymap(...)` (removed in pandas 3.0.6) with `df_ex.style.map(...)` so the single-hour SHAP table renders cleanly without `AttributeError`.
5. **Updated missing-report hints (Tabs 5, 6, 7):** Updated fallback instructions to reference `scripts/run_pipeline_opt_a.py`.

### B. `docs/mtech_report_outline.md`
1. **Chapter 2 (Section 2.2):** Clarified that `visibility_m` was audited and excluded from final Option A ML models due to 67–97 % missingness in Apr–Oct 2026.
2. **Chapter 5 (Conclusions & Limitations — previously stale pre-Option-A text):**
   - Replaced stale `0.363` / `1.000` / `0.335` / `31 % drop` / `2026 Jan–May only` bullets with exact Option A numbers: Random Forest (`PR-AUC = 0.240 [0.138, 0.354]`, Hour `F1 = 0.256 [0.154, 0.361]`, `OnsetR = 7.5%`), XGBoost (Hour `Precision = 0.422`, `F1 = 0.222`), Logistic Regression (Event `F1 = 0.346 [0.220, 0.474]`), and 1-hour Persistence (`Hour F1 = 0.662 [0.594, 0.710]`, `Event F1 = 0.682 [0.556, 0.768]`).
   - Updated seasonal findings (`Pre-monsoon RF F1 = 0.395, PR-AUC = 0.414` vs `Monsoon RF F1 = 0.220, PR-AUC = 0.230`), SHAP consensus features (`hour_sin`, `month_sin`, `temperature_c_chg3h`, `pressure_hpa_lag3h`, antecedent humidity/dew point), and row retention (`~22.7%` dropped -> `46,046` kept; `67` test storm spells).
3. **Appendix A:** Added `reports/step3_persistence_ci_events.json` and `reports/label_validation_spot_check_sample.csv`.

### C. `docs/presentation_slide_outline.md`
Rebuilt Slides 4–16 from scratch using only verified Option A, Persistence, Event/Bootstrap CI, Step 4 threshold/seasonal, and SHAP JSON/CSV values:
- Updated feature count (`53 -> 46`, `visibility_m` excluded), split summary (`26,855 / 6,965 / 12,224` rows; `199` test positives; `67` storm spells), and `scale_pos_weight=81.9`.
- Added Persistence (`thunder[t]`) alongside LR, RF, SVM, XGBoost, and Naïve on both hour-level and event-level slides with 95% block-bootstrap CIs.
- Updated Slide 11 RF threshold & seasonal numbers (`Pre-monsoon 33 pos: P=0.349, R=0.455, F1=0.395`; `Monsoon 164 pos: P=0.333, R=0.165, F1=0.220`), Slide 12 SHAP consensus features, and Slide 13 XGBoost single-hour `2025-05-05 18:00` IST example (`temperature_c_chg1h = -5.0 °C`, SHAP `+1.0585`; `prob = 0.5496` vs threshold `0.4633`).
- Included explicit hit definition (`t + 1 h`) and unvalidated METAR-only label disclaimer.

---

## 2. Pytest & Verification Results

```
.venv\Scripts\python.exe -m pytest tests -v --tb=short
============================= 131 passed in 5.89s =============================
```

- **131 passed, 0 failed** across all test files (`test_baseline_integrity.py`, `test_fix_optionA_visibility.py`, `test_leakage.py`, `test_missing_targets.py`, `test_persistence_ci_events.py`, `test_psv_ingestion.py`, `test_smoke.py`, `test_split_chronological.py`, `test_spot_check_and_hygiene.py`, `test_step2_improvements.py`, `test_timestamps.py`).
- `app/streamlit_app.py` passed Python AST syntax check (`streamlit_app.py AST OK`).
- `reports/baseline_lr_metrics.json` (`3,204` bytes) and `reports/baseline_lr_predictions.csv` (`197,990` bytes) remain untouched (`20-10-2026 06:55 PM`).

---

## 3. Clean Archive Packaging (`D:\thunderstorm_project_final_updated.zip`)

- **Archive path:** `D:\thunderstorm_project_final_updated.zip`
- **Archived files:** `115` files under `thunderstorm_project/`
- **Compressed size:** `8,161,048` bytes (`~7.78 MiB`)
- **Exclusions verified (`excluded_leaks = 0`):** `.venv/`, `__pycache__/`, `.pytest_cache/`, and all `*.bak` files excluded.
