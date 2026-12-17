# Step 4 Summary — Threshold Tuning & Seasonal/Yearly Evaluation

**Project:** ML-Based Short-Term Thunderstorm Forecasting — Ahmedabad Airport (VAAH)
**Date:** 2026-11-27
**Script:** `scripts/tune_and_evaluate.py`

---

## What Was Done

Step 4 implemented probability threshold tuning **strictly on the validation split (year 2024)** — the test set (2025–2026) was touched only once, at the end, for final reporting.

Three threshold selection criteria were applied to each model's validation probability scores:

| Criterion | What it does | Why you might use it |
|---|---|---|
| **max_f1** | Pick the threshold that gives the best F1 on the val set | Balanced default; best when precision and recall are equally important |
| **recall_ge70** | Lowest threshold that achieves ≥ 70 % recall on the val set | Safety-first: catch as many real storms as possible, accept more false alarms |
| **precision_ge50** | Lowest threshold that achieves ≥ 50 % precision on the val set | False-alarm-sensitive: only alert when you are fairly confident, accept missing events |

Seasonal performance was computed by grouping test timestamps into India Meteorological Department (IMD) seasons:
- **Winter:** December–February
- **Pre-monsoon:** March–May
- **Monsoon:** June–September
- **Post-monsoon:** October–November

Yearly performance was computed separately for 2025 and 2026.

---

## Data Split Reminder

| Split | Years | Rows | Positive storm hours |
|---|---|---|---|
| Train | 2020–2023 | 26,855 | 324 |
| Validation | 2024 | 6,964 | 76 |
| Test | 2025–2026 | 7,595 | 91 |

Thresholds were selected using the **validation** set only. All numbers in this summary come from the **test** set evaluation.

---

## Full Threshold Table — All Models × All Criteria

> All precision, recall, F1, and PR-AUC values are on the **held-out test set** (2025–2026).  
> PR-AUC does not change with threshold (it summarises the entire probability curve).

| Model | Criterion | Val threshold | Test Precision | Test Recall | Test F1 | Test PR-AUC | False Alarms | Missed |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | max_f1 | 0.944 | 0.287 | 0.319 | 0.302 | 0.279 | 72 | 62 |
| Logistic Regression | recall_ge70 | 0.643 | 0.079 | 0.802 | 0.144 | 0.279 | 851 | 18 |
| Logistic Regression | precision_ge50 | 0.995 | 0.600 | 0.033 | 0.062 | 0.279 | 2 | 88 |
| Random Forest | max_f1 | 0.499 | 0.833 | 0.220 | 0.348 | 0.363 | 4 | 71 |
| Random Forest | recall_ge70 | 0.130 | 0.092 | 0.703 | 0.164 | 0.363 | 628 | 27 |
| Random Forest | precision_ge50 | 0.571 | 0.933 | 0.154 | 0.264 | 0.363 | 1 | 77 |
| SVM (Linear) | max_f1 | 0.169 | 0.630 | 0.187 | 0.288 | 0.284 | 10 | 74 |
| SVM (Linear) | recall_ge70 | 0.026 | 0.086 | 0.802 | 0.155 | 0.284 | 775 | 18 |
| SVM (Linear) | precision_ge50 | 0.374 | 0.667 | 0.022 | 0.043 | 0.284 | 1 | 89 |
| XGBoost | max_f1 | 0.404 | 0.386 | 0.297 | 0.335 | 0.280 | 43 | 64 |
| XGBoost | recall_ge70 | 0.027 | 0.070 | 0.692 | 0.126 | 0.280 | 843 | 28 |
| XGBoost | precision_ge50 | 0.773 | 0.714 | 0.110 | 0.191 | 0.280 | 4 | 81 |

**Total test-set positives (true storm hours): 91**

---

## Precision / Recall Trade-off Analysis

### Best-F1 Operating Point (max_f1)

- **Random Forest** achieves the best PR-AUC (0.363) and the highest precision (0.833) at this point, with only 4 false alarms — but it catches only 20 out of 91 storms (recall 0.220). It is very conservative.
- **XGBoost** achieves the best balanced F1 (0.335) at this point, catching 27 storms with 43 false alarms — a more usable operating point.
- **SVM** produces good precision (0.630) with very few false alarms (10), but catches only 17 storms.
- **Logistic Regression** catches 29 storms but generates 72 false alarms (F1 0.302).

### High-Recall Operating Point (recall_ge70)

At this point every model catches roughly 70–80 % of storms, but false alarms explode:
- **LR and SVM** each generate 775–851 false alarms to catch ~73 of 91 storms.
- **XGBoost** generates 843 false alarms for 63 of 91 storms — worse than LR/SVM here.
- **Random Forest** is the best high-recall option: 628 false alarms to catch 64 of 91 storms (recall 0.703). Still very noisy.

This operating point could be useful for a first-pass screening system if forecasters can handle many false alarms, or if missing a storm is very costly (e.g. aviation safety alerts).

### High-Precision Operating Point (precision_ge50)

- **Random Forest** at threshold 0.571 achieves 93.3 % precision with just 1 false alarm — but misses 77 of 91 storms (recall 0.154). Useful only for rare, very high-confidence alerts.
- **SVM** at threshold 0.374 gives 66.7 % precision but misses 89 of 91 storms — almost no utility.
- **LR** at threshold 0.995 gives 60 % precision with 2 false alarms but catches only 3 storms.
- **XGBoost** at threshold 0.773 gives 71.4 % precision with 4 false alarms, catching 10 storms — the best practical high-precision point overall.

---

## Seasonal Breakdown — max_f1 Threshold (Test 2025–2026)

| Model | Season | Storm Events | Precision | Recall | F1 | False Alarms | Missed |
|---|---|---|---|---|---|---|---|
| Logistic Regression | Winter | 0 | 0.000 | — | 0.000 | 1 | 0 |
| Logistic Regression | Pre-monsoon | 29 | 0.800 | 0.276 | 0.410 | 2 | 21 |
| Logistic Regression | Monsoon | 60 | 0.244 | 0.350 | 0.288 | 65 | 39 |
| Logistic Regression | Post-monsoon | 2 | 0.000 | 0.000 | 0.000 | 4 | 2 |
| Random Forest | Winter | 0 | 0.000 | — | 0.000 | 0 | 0 |
| Random Forest | Pre-monsoon | 29 | 1.000 | 0.345 | 0.513 | 0 | 19 |
| Random Forest | Monsoon | 60 | 0.714 | 0.167 | 0.270 | 4 | 50 |
| Random Forest | Post-monsoon | 2 | 0.000 | 0.000 | 0.000 | 0 | 2 |
| SVM (Linear) | Winter | 0 | 0.000 | — | 0.000 | 0 | 0 |
| SVM (Linear) | Pre-monsoon | 29 | 0.857 | 0.207 | 0.333 | 1 | 23 |
| SVM (Linear) | Monsoon | 60 | 0.579 | 0.183 | 0.279 | 8 | 49 |
| SVM (Linear) | Post-monsoon | 2 | 0.000 | 0.000 | 0.000 | 1 | 2 |
| XGBoost | Winter | 0 | 0.000 | — | 0.000 | 0 | 0 |
| XGBoost | Pre-monsoon | 29 | 0.550 | 0.379 | 0.449 | 9 | 18 |
| XGBoost | Monsoon | 60 | 0.372 | 0.267 | 0.311 | 27 | 44 |
| XGBoost | Post-monsoon | 2 | 0.000 | 0.000 | 0.000 | 7 | 2 |

### Key Seasonal Observations

**Winter (December–February):**
- 0 storm events in the 2025–2026 test period. All models correctly produce no or minimal alerts — only LR generates 1 false alarm. This is expected; Ahmedabad rarely sees thunderstorms in winter.

**Pre-monsoon (March–May) — Best season for all models:**
- 29 events. This is where models perform most reliably.
- **Random Forest is perfect in precision: 1.000 precision, 0 false alarms**, catching 10 of 29 storms.
- **XGBoost has the best recall here (0.379)**, catching 11 of 29 storms with 9 false alarms and the best F1 (0.449).
- Pre-monsoon storms tend to have clearer meteorological signatures, making them easier to predict from surface-level features.

**Monsoon (June–September) — Most storms, hardest season:**
- 60 events (66 % of all test-set storms). Precision drops for every model because the background frequency of near-storm conditions is very high.
- **LR has the best monsoon recall (0.350)** catching 21 of 60, but generates 65 false alarms.
- **RF is most precise (0.714)** in monsoon but catches only 10 of 60 storms.
- Overall monsoon F1 scores are lower than pre-monsoon, reflecting the difficulty of separating storms from heavy rain and convective but non-stormy hours using only surface observations.

**Post-monsoon (October–November):**
- Only 2 events — too few for reliable metrics. All models miss both events. XGBoost generates 7 false alarms in this season, the highest of all models.

---

## Yearly Breakdown

| Year | Positive storm hours in test set |
|---|---|
| 2025 | 91 (all test positives) |
| 2026 | 0 (Jan–May 2026 only; monsoon not yet reached) |

All 91 test positives fall in **2025**. The 2026 portion of the test set covers only January–May, before the monsoon season, so there are no recorded storm hours. All models correctly produce zero or near-zero alerts in this period.

---

## Files Saved

| File | Description |
|---|---|
| `reports/step4_threshold_analysis.json` | Structured JSON with all threshold values, test metrics, seasonal and yearly breakdowns for all 4 models × 3 criteria |
| `reports/step4_experiment_card.md` | Machine-readable experiment card with dataset version, split, features, and results |
| `reports/step4_predictions/logistic_regression_val_predictions.csv` | Val set probabilities + labels for LR |
| `reports/step4_predictions/logistic_regression_test_predictions.csv` | Test set probabilities + labels for LR |
| `reports/step4_predictions/random_forest_val_predictions.csv` | Val set probabilities + labels for RF |
| `reports/step4_predictions/random_forest_test_predictions.csv` | Test set probabilities + labels for RF |
| `reports/step4_predictions/svm_linear_val_predictions.csv` | Val set probabilities + labels for SVM |
| `reports/step4_predictions/svm_linear_test_predictions.csv` | Test set probabilities + labels for SVM |
| `reports/step4_predictions/xgboost_val_predictions.csv` | Val set probabilities + labels for XGBoost |
| `reports/step4_predictions/xgboost_test_predictions.csv` | Test set probabilities + labels for XGBoost |

The original baseline files `reports/baseline_lr_metrics.json` and `reports/baseline_lr_predictions.csv` were **not modified**.

---

## Overall Recommendation (at max_f1 threshold)

For this dataset and task, **Random Forest** is the most reliable model overall:
- Highest PR-AUC (0.363) — meaning its probability scores are the most informative across all thresholds.
- Best precision (0.833) with the fewest false alarms (4) at the balanced operating point.
- Best pre-monsoon performance (1.000 precision, 0 false alarms).

**XGBoost** offers the best F1 score (0.335) and the most balanced trade-off in monsoon, making it a strong second choice especially when missing storms is costlier than false alarms.

If catching storms is the priority (aviation safety, emergency alerts), use **recall_ge70** with **Random Forest** as the best compromise: 70 % recall with 628 false alarms rather than 775–851 for other models.

---

## Remaining Caveats

1. **Labels are not independently validated.** The thunderstorm label is derived from METAR `present_weather` codes only. Cross-validation against IMD lightning records or radar data has not been done.
2. **31 % of rows are dropped** after lag/rolling feature generation (mostly due to missing visibility and dew point records). This may bias results toward periods with more complete data.
3. **Models are not persisted to disk.** Rerunning the scripts will retrain from scratch. Serializing models with `joblib` is a recommended next step.
4. **SHAP analysis not done.** The `shap` package is not installed in the environment. Feature importance is currently RF's built-in impurity importance only.
5. **2026 test data is partial (Jan–May only).** Year-over-year comparisons are not meaningful with this imbalance.
6. **Post-monsoon metrics are unreliable** due to only 2 events in the test period.
7. **Fraction-based vs. calendar split trade-off:** Calendar-year splits (used here) are more realistic for a production forecasting system but mean the amount of training data is fixed by which years had complete records, not by a chosen ratio.
8. **SVM is calibrated via LinearSVC + CalibratedClassifierCV (isotonic).** The calibration may be imperfect with small validation sizes, which can shift probability thresholds compared to a natively probabilistic model.
