# Fix Step 3 — Persistence Baseline, Event-Level Metrics & Block-Bootstrap Confidence Intervals

**Date:** 2026-12-07
**Script:** `scripts/evaluate_persistence_ci_events.py`
**Module updated:** `src/thunderstorm/future/evaluation.py`
**Protected files untouched:** `data/raw/`, `reports/baseline_lr_metrics.json`, `reports/baseline_lr_predictions.csv`

> [!IMPORTANT]
> **What a positive hit means:** In this 1-hour-ahead pipeline (`thunder_next_1h`), a positive hit
> (true positive) means the model **correctly predicted thunderstorm occurrence in the next hour
> (`t + 1 h`)**.
>
> **Validation disclaimer:** All thunderstorm labels are derived solely from METAR `present_weather`
> (`TS*`) codes in NOAA GHCNh data for station INMU0020507 (Ahmedabad) and are **not yet
> independently validated against IMD or lightning network data**.

---

## 1. Test Split Evaluated (Identical Across All Models)

- **Period:** `2025-01-01 01:00:00` to `2026-10-18 08:00:00` (Option A: 46 features, `visibility_m` excluded)
- **Rows:** `12,224` hours
- **True positive storm hours (`y_true == 1`):** `199`
- **True negative hours (`y_true == 0`):** `12,025`
- **Contiguous true storm events (spells, `quiet_hours = 3`):** `67`
- **Bootstrap clusters:** `625` event-preserving calendar-day blocks (midnight-crossing storm spells stay intact within one cluster)

---

## 2. Plain-English Definitions

| Metric / Concept | Exact Definition |
|---|---|
| **Persistence baseline** | Predict thunder in the next hour (`t + 1 h`) if and only if the prior hour (`t`) had a METAR thunder report (`y_pred[t] = 1` when `thunder_flag[t] == 1`). Verified `0` unobserved (`NaN`) prior-hour rows in the test split. Deterministic binary rule, so continuous probability PR-AUC is **N/A**. |
| **Contiguous storm spell (true event)** | Positive target hours (`t + 1 h` where `y_true == 1`) grouped together when separated by `<= 3` quiet hours (matching `analysis.thunder_onsets(quiet_hours=3)`). Yields `67` true storm spells in the test split. |
| **Predicted alarm episode** | Positive predicted target hours (`t + 1 h` where `y_pred == 1`) grouped when separated by `<= 3` quiet hours. |
| **Event Recall (Event Hit Rate)** | Fraction of the `67` true storm spells `[s_start, s_end]` that receive at least one `y_pred == 1` inside `[s_start, s_end]` (strict overlap, `lead_tolerance_h = 0`). Also evaluated with a 2-hour pre-onset window (`lead_tolerance_h = 2`). |
| **Onset Hit Rate** | Fraction of true storm spells where `y_pred == 1` specifically on the **very first hour** `s_start` of the spell (meaning the alarm was raised at `s_start - 1 h`). |
| **Event Precision** | Fraction of predicted alarm episodes that overlap at least one true storm spell; remaining episodes are **False-Alarm Episodes**. |
| **Event F1** | Harmonic mean of Event Precision and Event Recall. |
| **Mean Detection Offset (h)** | Among detected spells, average `(first_alarm_in_window - s_start)` in hours (`0.0 h` = caught at onset; `> 0 h` = caught *after* the storm already started; `< 0 h` = early warning). |
| **95% Block-Bootstrap CI** | `1,000` bootstrap replicates (`random_state = 42`) resampling the `625` event-preserving calendar-day blocks with replacement (2.5th to 97.5th percentile). Blocks keep diurnal cycles and midnight-crossing storm spells intact, and synthetic timeline spacing prevents artificial episode merging across resampled blocks. |

---

## 3. Hour-Level Comparison (12,224 Test Hours, 199 Positives)

*(Source: `reports/step3_persistence_ci_events.json` & `reports/model_comparison_metrics.json`)*

| Model | Precision | Recall | F1 | PR-AUC | False Alarms | Missed Events |
|---|---|---|---|---|---|---|
| **Persistence (prior hour thunder)** | **0.6650** | **0.6583** | **0.6616** | N/A *(binary rule)* | 66 | 68 |
| Logistic Regression | 0.3939 | 0.1307 | 0.1962 | 0.1996* | 40 | 173 |
| Random Forest | 0.3256 | 0.2111 | 0.2561 | **0.2396** | 87 | 157 |
| SVM (Linear) | 0.4058 | 0.1407 | 0.2090 | 0.1992* | 41 | 171 |
| XGBoost | 0.4225 | 0.1508 | 0.2222 | 0.1959 | 41 | 169 |
| Naïve (all-negative) | 0.0000 | 0.0000 | 0.0000 | 0.0163 | 0 | 199 |

*\*Note: `reports/step3_persistence_ci_events.json` computes PR-AUC from the saved 4-decimal rounded CSV `y_prob` (`0.1996` for LR, `0.1992` for SVM), whereas `reports/model_comparison_metrics.json` records unrounded in-memory PR-AUC (`0.1997` for LR, `0.1994` for SVM).*

---

## 4. Event-Level Comparison (67 True Storm Spells, `quiet_hours = 3 h`)

### A. Strict Spell Overlap (`lead_tolerance_h = 0`)

| Model | Event Precision | Event Recall | Event F1 | Hits / 67 | Missed | Onset Hit Rate | FA Episodes | Mean Offset (h) |
|---|---|---|---|---|---|---|---|---|
| **Persistence** | **0.6923** | **0.6716** | **0.6818** | **45 / 67** | **22** | 0.0448 *(3/67)* | 20 | +0.96 h |
| Logistic Regression | 0.4865 | 0.2687 | 0.3462 | 18 / 67 | 49 | 0.0448 *(3/67)* | 19 | +1.33 h |
| Random Forest | 0.3056 | 0.2985 | 0.3020 | 20 / 67 | 47 | **0.0746** *(5/67)* | 50 | +1.30 h |
| SVM (Linear) | 0.4500 | 0.2687 | 0.3364 | 18 / 67 | 49 | 0.0448 *(3/67)* | 22 | +1.39 h |
| XGBoost | 0.3810 | 0.2388 | 0.2936 | 16 / 67 | 51 | 0.0597 *(4/67)* | 26 | +1.38 h |
| Naïve (all-negative) | 0.0000 | 0.0000 | 0.0000 | 0 / 67 | 67 | 0.0000 *(0/67)* | 0 | N/A |

### B. Early-Warning Sensitivity (`lead_tolerance_h = 2 h`, `[s_start - 2 h, s_end]`)

| Model | Event Precision | Event Recall | Event F1 | Hits / 67 | FA Episodes | Mean Offset (h) |
|---|---|---|---|---|---|---|
| Persistence | 0.6923 | 0.6716 | 0.6818 | 45 / 67 | 20 | +0.96 h |
| Logistic Regression | 0.5405 | 0.2836 | 0.3720 | 19 / 67 | 17 | +0.89 h |
| Random Forest | 0.3056 | **0.3134** | 0.3094 | 21 / 67 | 50 | **+0.57 h** |
| SVM (Linear) | 0.5250 | 0.2985 | 0.3806 | 20 / 67 | 19 | +0.85 h |
| XGBoost | 0.4048 | 0.2537 | 0.3119 | 17 / 67 | 25 | +0.88 h |

---

## 5. 95% Block-Bootstrap Confidence Intervals (1,000 Replicates, Seed = 42)

### Hour-level 95% CIs

| Model | Precision [95% CI] | Recall [95% CI] | F1 [95% CI] | PR-AUC [95% CI] |
|---|---|---|---|---|
| Persistence | 0.665 [0.598, 0.717] | 0.658 [0.592, 0.707] | 0.662 [0.594, 0.710] | N/A |
| Logistic Regression | 0.394 [0.227, 0.580] | 0.131 [0.072, 0.193] | 0.196 [0.114, 0.282] | 0.200 [0.131, 0.293] |
| Random Forest | 0.326 [0.186, 0.465] | 0.211 [0.126, 0.313] | 0.256 [0.154, 0.361] | 0.240 [0.138, 0.354] |
| SVM (Linear) | 0.406 [0.246, 0.572] | 0.141 [0.081, 0.206] | 0.209 [0.126, 0.294] | 0.199 [0.129, 0.293] |
| XGBoost | 0.422 [0.241, 0.589] | 0.151 [0.075, 0.237] | 0.222 [0.117, 0.331] | 0.196 [0.117, 0.291] |
| Naïve (all-negative) | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.000 [0.000, 0.000] | 0.016 [0.011, 0.022] |

### Event-level 95% CIs (strict overlap)

| Model | Event Precision [95% CI] | Event Recall [95% CI] | Event F1 [95% CI] | Onset Hit Rate [95% CI] |
|---|---|---|---|---|
| Persistence | 0.692 [0.549, 0.766] | 0.672 [0.558, 0.776] | 0.682 [0.556, 0.768] | 0.045 [0.000, 0.102] |
| Logistic Regression | 0.487 [0.317, 0.652] | 0.269 [0.162, 0.382] | 0.346 [0.220, 0.474] | 0.045 [0.000, 0.100] |
| Random Forest | 0.306 [0.187, 0.410] | 0.299 [0.193, 0.413] | 0.302 [0.196, 0.396] | 0.075 [0.014, 0.159] |
| SVM (Linear) | 0.450 [0.313, 0.600] | 0.269 [0.172, 0.377] | 0.336 [0.230, 0.453] | 0.045 [0.000, 0.100] |
| XGBoost | 0.381 [0.225, 0.525] | 0.239 [0.132, 0.348] | 0.294 [0.174, 0.404] | 0.060 [0.013, 0.125] |

---

## 6. Key Scientific Interpretation

1. **Persistence strongly outperforms ML models on overall hour-level F1 (`0.662` vs `0.196–0.256`) and overall spell F1 (`0.682` vs `0.294–0.346`):**
   - Storms at Ahmedabad last ~3 hours per spell on average (`199 / 67 = 2.97 h`), so once a thunderstorm starts at hour `t`, predicting it continues at `t + 1 h` scores `131` continuation hits.
   - Crucially, the ML models are **excluded from seeing `thunder[t]`** by strict anti-leakage rules (`assert_no_target_leakage`), so they predict solely from non-weather-code surface measurements (temperature, humidity, dew point, pressure, wind, time).
2. **Persistence fails at storm initiation (`Onset Hit Rate = 4.5%`, `3/67` edge cases):**
   - Even those 3 onset hits only happen when the preceding storm hour `s_start - 1 h` was dropped as a target row due to missing feature values at `s_start - 2 h`; for any clean continuous sequence starting from clear air, Persistence gets **0%** onset detection and lags by `+1 h` on multi-hour storms (`mean offset = +0.96 h`), while generating `20` isolated false-alarm episodes after 1-hour storms end.
   - **Random Forest** achieves the highest onset detection (`7.5%`, `5/67`, 95% CI `[1.4%, 15.9%]`) and beats the naïve base-rate PR-AUC (`0.016`) by ~15× (`0.240`, 95% CI `[0.138, 0.354]`).
3. **Wide bootstrap CIs reflect limited independent storm sample size:**
   - With `67` storm spells in the 2025–2026 test split, ML model F1 CIs span roughly `±0.10–0.11`, and the four ML models have substantially overlapping intervals (meaning no single ML classifier statistically dominates all others).
4. **Actionable thesis takeaway:** Pure single-station surface meteorology without current-hour `thunder[t]` or upper-air instability / radar features does **not** beat 1-hour persistence on overall F1. Combining allowed issue-time `thunder[t]` state (per `docs/baseline_evaluation_plan.md` Section 8.2) or upper-air indices (CAPE/LI from reanalysis) is the clear next step for surpassing persistence.

---

## 7. Test Results & Verification

```
.venv\Scripts\python.exe -m pytest tests -v
============================= 126 passed in 12.70s =============================
```

- `tests/test_persistence_ci_events.py`: **11 new unit + integration tests** covering persistence alignment, `NaN` safety guard, hour-level metrics, contiguous storm clustering (`quiet_hours=3`), onset vs continuation detection, `lead_tolerance_h=2`, midnight-crossing cluster merging, fixed-seed bootstrap reproducibility, and generated JSON/CSV artifacts.
- All `115` existing tests remain passing (`126` total).
- `reports/baseline_lr_metrics.json` and `reports/baseline_lr_predictions.csv` confirmed unmodified (`20-10-2026 06:55 PM`).
- `app/streamlit_app.py`, `scripts/run_pipeline_opt_a.py`, and `scripts/evaluate_persistence_ci_events.py` passed AST syntax verification.

---

## 8. Saved / Updated Files

| File | Role |
|---|---|
| `src/thunderstorm/future/evaluation.py` | Added `persistence_predictions`, `hourly_classification_metrics`, `evaluate_events`, `assign_event_preserving_day_blocks`, `block_bootstrap_confidence_intervals` |
| `scripts/evaluate_persistence_ci_events.py` | Standalone evaluation script on held-out test split |
| `scripts/run_pipeline_opt_a.py` | Wired Phase 5 to automatically run persistence/event/CI evaluation |
| `reports/model_comparison_predictions/persistence_predictions.csv` | Persistence binary predictions on exact 12,224 test rows |
| `reports/step3_persistence_ci_events.json` | Full hour-level, strict/lead-2h event-level, and 95% bootstrap CI results |
| `reports/model_comparison_metrics.json` | Updated to include `persistence` alongside ML models and `naive_all_negative` |
| `app/streamlit_app.py` | Added Persistence bar/row support and Event-Level + 95% CI table in Model Comparison tab |
| `docs/mtech_report_outline.md` | Updated to Option A + Persistence + Event/CI results and added explicit positive-hit & METAR validation disclaimer |
| `tests/test_persistence_ci_events.py` | 11 new tests for persistence, event metrics, and bootstrap CIs |
| `reports/fix_step3_persistence_ci_summary.md` | This summary report |
