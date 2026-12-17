# Model v2 Comparison Summary — Issue-Time Thunder-State Features

**Date:** 2026-12-07
**Script:** `scripts/train_v2_pipeline.py`
**Protected files untouched:** `data/raw/`, `reports/baseline_lr_metrics.json`, `reports/baseline_lr_predictions.csv` (`20-10-2026 06:55 PM`)
**Archived Option A v1 baseline:** `reports/option_a_v1_metrics.json`, `reports/option_a_v1_persistence_ci_events.json`, `reports/option_a_v1_threshold_analysis.json`, `reports/option_a_v1_predictions/`

> [!IMPORTANT]
> **Research Prototype Disclaimer:** All models are trained and evaluated on historical NOAA GHCNh
> observations for station **INMU0020507 (Ahmedabad Airport, VAAH)** and are **NOT operationally
> validated** for real-world weather forecasting or aviation decisions.
>
> **Hit & Label Definition:** A positive hit means correctly predicting thunderstorm occurrence in the
> **next hour (`t + 1 h`)**, where thunderstorm labels (`thunder_next_1h`) are derived solely from
> METAR `present_weather` (`TS*`) codes and are **not yet independently validated against IMD or
> lightning network data**. Unobserved hours remain `NaN` (never assumed `0`), and rain codes are
> never used as a thunderstorm proxy.

---

## 1. What Changed in Model v2 (`46 -> 50` Features)

Kept the exact `46` Option A features (`visibility_m` and its 6 lag/change derivatives remain excluded) and added **4 issue-time thunder-state features** strictly known at forecast origin hour `t` (`<= t`):

1. `thunder_now`: observed thunder flag at hour `t` (`1.0` / `0.0` / `NaN` when unobserved)
2. `thunder_lag1h`: observed thunder flag at `t - 1 h`
3. `thunder_lag3h`: observed thunder flag at `t - 3 h`
4. `hours_since_last_thunder`: hours elapsed since the most recent observed thunder at or before `t` (`0.0` when `thunder_now == 1`, capped cleanly at `168` hours = 7 days, `NaN` when `t` is unobserved; computed strictly via a causal forward scan `<= t`)

### Leakage Guard Update (`src/thunderstorm/future/features.py`)
`assert_no_target_leakage(feature_columns, allow_issue_time_thunder=True)` was deliberately updated to permit the 4 explicit names in `ISSUE_TIME_THUNDER_FEATURES` (since observations at `<= t` are genuinely available at forecast issue time `t` when predicting `t + 1 h`, matching the operational information available to 1-hour persistence), while strictly continuing to ban:
- Future target columns (`thunder_next_*`, `target_*`, or explicit `target_columns`)
- Raw unguarded label source columns (`thunder`, `present_weather`)
- Any issue-time thunder feature if `allow_issue_time_thunder=False` (for pure sensor-only Option A v1 audits)

### Identical Split & Row Survival (`46,046` Rows Total)
Because Option A v1 already required hours `t`, `t - 1 h`, and `t - 3 h` to be observed for temperature/pressure lags, adding the 4 issue-time thunder features preserved the **exact same sample set** (`100%` paired comparison):
- **Train (`2020-01-01` to `2023-12-31`):** `26,855` rows, `324` positives (`81.9 : 1` neg:pos)
- **Validation (`2024-01-01` to `2024-12-31`):** `6,965` rows, `76` positives (`90.6 : 1`)
- **Held-out Test (`2025-01-01` to `2026-10-18`, 6-h gap):** `12,224` rows, `199` positive hours, `67` contiguous storm spells (`quiet_hours = 3`), `625` event-preserving day blocks (`1,000` bootstrap replicates, `random_state = 42`).

Imputers/scalers were fit strictly on training (`2020–2023`); thresholds were tuned strictly on validation (`2024`); test was evaluated once.

---

## 2. Hour-Level Comparison: Persistence vs. Option A v1 vs. Model v2 (`max_f1` Threshold)

*(Sources: `reports/v2_vs_v1_comparison.json`, `reports/model_comparison_metrics.json`, `reports/option_a_v1_persistence_ci_events.json`)*

| Model | Version / Threshold (Val) | Precision `[95% CI]` | Recall `[95% CI]` | F1 `[95% CI]` | PR-AUC `[95% CI]` | FA | Missed |
|---|---|---|---|---|---|---|---|
| **Persistence** (`thunder[t]`) | Binary rule (`thr = N/A`) | `0.665` `[0.598, 0.717]` | `0.658` `[0.592, 0.707]` | **`0.662`** `[0.594, 0.710]` | N/A *(binary)* | `66` | `68` |
| **Logistic Regression** | v1 (`46 feat`, `thr=0.943`) | `0.394` `[0.227, 0.580]` | `0.131` `[0.072, 0.193]` | `0.196` `[0.114, 0.282]` | `0.200` `[0.131, 0.293]` | `40` | `173` |
| **Logistic Regression** | **v2** (`50 feat`, `thr=0.974`) | `0.663` `[0.579, 0.724]` | `0.553` `[0.488, 0.609]` | **`0.603`** `[0.534, 0.655]` | **`0.532`** `[0.439, 0.612]` | `56` | `89` |
| **Random Forest** | v1 (`46 feat`, `thr=0.321`) | `0.326` `[0.186, 0.465]` | `0.211` `[0.126, 0.313]` | `0.256` `[0.154, 0.361]` | `0.240` `[0.138, 0.354]` | `87` | `157` |
| **Random Forest** | **v2** (`50 feat`, `thr=0.501`) | `0.665` `[0.598, 0.717]` | `0.658` `[0.592, 0.707]` | **`0.662`** `[0.594, 0.710]` | **`0.543`** `[0.428, 0.642]` | `66` | `68` |
| **SVM (Linear)** | v1 (`46 feat`, `thr=0.097`) | `0.406` `[0.246, 0.572]` | `0.141` `[0.081, 0.206]` | `0.209` `[0.126, 0.294]` | `0.199` `[0.129, 0.293]` | `41` | `171` |
| **SVM (Linear)** | **v2** (`50 feat`, `thr=0.217`) | `0.641` `[0.549, 0.713]` | `0.538` `[0.455, 0.606]` | **`0.585`** `[0.503, 0.648]` | **`0.522`** `[0.432, 0.601]` | `60` | `92` |
| **XGBoost** | v1 (`46 feat`, `thr=0.463`) | `0.422` `[0.241, 0.589]` | `0.151` `[0.075, 0.237]` | `0.222` `[0.117, 0.331]` | `0.196` `[0.117, 0.291]` | `41` | `169` |
| **XGBoost** | **v2** (`50 feat`, `thr=0.558`) | `0.652` `[0.568, 0.717]` | `0.528` `[0.456, 0.585]` | **`0.583`** `[0.513, 0.638]` | **`0.522`** `[0.412, 0.615]` | `56` | `94` |
| **Naïve (all-negative)** | All zeros | `0.000` `[0.000, 0.000]` | `0.000` `[0.000, 0.000]` | `0.000` `[0.000, 0.000]` | `0.016` `[0.011, 0.022]` | `0` | `199` |

### Threshold Operating-Point Gain (Step 4 — Random Forest v2 vs. v1)
- At `recall_ge70` (`val_thr = 0.1339`), **RF v2** reaches `Recall = 0.7638` (`152/199` storm hours) with `485` false alarms (`P = 0.2386, F1 = 0.3636`), cutting false alarms by **59%** vs. RF v1 (`1,187` false alarms at `Recall = 0.6482`).
- At `precision_ge50` (`val_thr = 0.3124`), **RF v2** reaches `P = 0.6291, R = 0.6734` (`134/199` hours caught — 3 more than persistence!), `F1 = 0.6505`, `FA = 79`.

---

## 3. Event-Level & Onset Comparison (`67` Contiguous Spells, `quiet_hours = 3 h`, Strict Overlap)

| Model | Ver | Event Prec `[95% CI]` | Event Recall (`Hits/67`) | Event F1 `[95% CI]` | Onset Hit Rate `[95% CI]` | FA Ep | Mean Offset (h) |
|---|---|---|---|---|---|---|---|
| **Persistence** | Rule | `0.692` `[0.549, 0.766]` | `0.672` (`45/67`) | **`0.682`** `[0.556, 0.768]` | `0.045` (`3/67`) `[0.000, 0.102]` | `20` | `+0.96 h` |
| **Logistic Reg** | v1 | `0.487` `[0.317, 0.652]` | `0.269` (`18/67`) | `0.346` `[0.220, 0.474]` | `0.045` (`3/67`) `[0.000, 0.100]` | `19` | `+1.33 h` |
| **Logistic Reg** | **v2** | `0.667` `[0.517, 0.746]` | `0.612` (`41/67`) | **`0.638`** `[0.500, 0.726]` | `0.045` (`3/67`) `[0.000, 0.102]` | `21` | `+0.98 h` |
| **Random Forest** | v1 | `0.306` `[0.187, 0.410]` | `0.299` (`20/67`) | `0.302` `[0.196, 0.396]` | **`0.075`** (`5/67`) `[0.014, 0.159]` | `50` | `+1.30 h` |
| **Random Forest** | **v2** | `0.692` `[0.549, 0.766]` | `0.672` (`45/67`) | **`0.682`** `[0.556, 0.768]` | `0.045` (`3/67`) `[0.000, 0.102]` | `20` | `+0.96 h` |
| **SVM (Linear)** | v1 | `0.450` `[0.313, 0.600]` | `0.269` (`18/67`) | `0.336` `[0.230, 0.453]` | `0.045` (`3/67`) `[0.000, 0.100]` | `22` | `+1.39 h` |
| **SVM (Linear)** | **v2** | `0.635` `[0.485, 0.730]` | `0.582` (`39/67`) | **`0.607`** `[0.477, 0.705]` | **`0.060`** (`4/67`) `[0.013, 0.127]` | `23` | `+1.13 h` |
| **XGBoost** | v1 | `0.381` `[0.225, 0.525]` | `0.239` (`16/67`) | `0.294` `[0.174, 0.404]` | `0.060` (`4/67`) `[0.013, 0.125]` | `26` | `+1.38 h` |
| **XGBoost** | **v2** | `0.677` `[0.532, 0.753]` | `0.627` (`42/67`) | **`0.651`** `[0.529, 0.735]` | `0.030` (`2/67`) `[0.000, 0.077]` | `20` | `+1.19 h` |

*(Note: Under `lead_tolerance_h = 2 h`, Model v2 event hits/precision stayed identical to strict overlap across all 4 models, with SVM mean offset improving slightly from `+1.13 h` to `+1.05 h`.)*

---

## 4. Honest Scientific Analysis & SHAP Insights

1. **Massive jump over Option A v1:** Adding the 4 issue-time thunder-state features boosted PR-AUC by ~`+0.30` to `+0.33` across every model (`0.240 -> 0.543` for Random Forest) and more than doubled F1 across all four classifiers (`0.196–0.256` -> `0.583–0.662`).
2. **Model v2 vs. Persistence — an essential nuance:** At the `max_f1` operating threshold, **Random Forest v2 matches persistence identically** (`F1 = 0.662`, `Event F1 = 0.682`, `45/67` spells, `66` FA, `68` misses), while LR, SVM, and XGBoost fall slightly below persistence (`0.583–0.603`). None of the Model v2 classifiers **surpass** 1-hour persistence on headline `max_f1` F1. Why?
   - **SHAP top features confirm it:** In `reports/shap/global_importance_all_models.csv`, `hours_since_last_thunder` and `thunder_now` immediately became dominant predictors (#1 and #2 for Random Forest; `hours_since_last_thunder` is #2 in XGBoost, #3 in SVM, #4 in LR). Tree models effectively learned the strong persistence continuation rule (`thunder_now == 1 -> storm next hour`) while gaining calibrated probability scores (`PR-AUC = 0.5431`) that persistence lacks!
3. **Why storm *onset* detection dropped slightly in RF/XGB v2 (`7.5% -> 4.5%` / `6.0% -> 3.0%`):**
   - When `thunder_now` is included, `max_f1` optimization on the `2024` validation set pushes the classification threshold higher (`0.321 -> 0.501` for RF, `0.463 -> 0.558` for XGBoost) to keep precision high when `thunder_now == 1`. That higher bar filters out weaker surface-sensor precursor signals when `thunder_now == 0`, sacrificing storm-initiation alerts unless a lower operating threshold (such as RF v2 `recall_ge70` at `thr = 0.1339` or a dedicated **onset-only classifier trained specifically on `thunder_now == 0` rows**) is used.

---

## 5. Pytest Output (Observed)

```
.venv\Scripts\python.exe -m pytest tests -v --tb=short
============================= test session starts =============================
platform win32 -- Python 3.14.3, pytest-9.1.1, pluggy-1.7.0 -- D:\thunderstorm_project\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: D:\thunderstorm_project
plugins: anyio-4.15.1
collecting ... collected 142 items
...
============================= 142 passed in 5.61s =============================
```

- `131` existing tests + **`11` new Model v2 tests** in `tests/test_v2_issue_time_features.py` (testing exact values, NaN preservation, capping at `cap_hours`, strict zero-future-leakage under future mutation and history truncation, `assert_no_target_leakage` behavior with `allow_issue_time_thunder=True/False` plus blocking `target_*` / `thunder_next_*` / raw `thunder` / `present_weather`, and Model v2 JSON artifact integrity).

---

## 6. Saved Output Files

| File | Role |
|---|---|
| `src/thunderstorm/future/features.py` | Added `ISSUE_TIME_THUNDER_FEATURES`, `add_issue_time_thunder_features`, and updated `assert_no_target_leakage` |
| `scripts/train_v2_pipeline.py` | Reproducible Model v2 training, Step 4 thresholds, event/bootstrap CI, and SHAP pipeline |
| `tests/test_v2_issue_time_features.py` | 11 new unit & integration tests for issue-time features & leakage guard |
| `reports/option_a_v1_*` & `reports/option_a_v1_predictions/` | Archived Option A v1 (46-feature) reports & test predictions |
| `reports/model_comparison_metrics.json` | Updated Model v2 + Persistence comparison metrics |
| `reports/step3_persistence_ci_events.json` | Model v2 + Persistence hour-level, event-level, and 95% bootstrap CIs |
| `reports/step4_threshold_analysis.json` | Model v2 validation-tuned operating points & seasonal/yearly breakdowns |
| `reports/v2_vs_v1_comparison.json` | Direct side-by-side JSON comparing Option A v1 vs Model v2 vs Persistence |
| `reports/shap/` | Updated SHAP global rankings for Model v2 |
| `reports/v2_step1_model_comparison_summary.md` | This summary |
