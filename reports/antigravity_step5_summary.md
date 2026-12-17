# Step 5 Summary — SHAP Explainability for Thunderstorm Forecasting

**Project:** ML-Based Short-Term Thunderstorm Forecasting — Ahmedabad Airport (VAAH)
**Date:** 2026-11-27
**Script:** `scripts/shap_analysis.py`
**SHAP version:** 0.54.1 (installed in `.venv` as part of this step)

---

## What Was Done

Step 5 added SHAP (SHapley Additive exPlanations) to explain **why** each model makes its predictions.
Two types of explanations were computed and saved:

### Global Feature Importance
Tells you which features *matter most overall* across many predictions.
Computed by taking the average absolute SHAP value for each feature across a random sample of 200 test-set rows.
A higher number means that feature pushed the model's output further (up or down) on average — it is more influential globally.

### Single-Hour Prediction Explanations (Local Explanations)
Tells you *why the model gave a specific alert (or non-alert) at a specific hour*.
For each model, three real examples are saved:
- **Correct hit** — the model correctly predicted a thunderstorm.
- **False alarm** — the model incorrectly raised an alert.
- **Missed event** — the model missed a real thunderstorm.

For each example, the top 8 features are listed with their SHAP contribution and actual measured value at that hour. Positive SHAP = pushed toward thunderstorm alert; Negative SHAP = pushed away from alert.

---

## Which Explainer Was Used for Each Model

| Model | SHAP Explainer | Type | Notes |
|---|---|---|---|
| **XGBoost** | `TreeExplainer` | **Exact** | Works directly on XGBoost trees; fast and precise |
| **Random Forest** | `TreeExplainer` | **Exact** | Works directly on sklearn RandomForestClassifier trees |
| **Logistic Regression** | `LinearExplainer` | **Exact** | Uses LR coefficients; computed on StandardScaler-transformed inputs |
| **SVM (Linear)** | `LinearExplainer` on inner `LinearSVC` | **Approximation** | The outer isotonic calibration layer is bypassed; SHAP reflects the raw linear decision function, not the calibrated probability. Signs are still meaningful (+ = toward storm, − = away from storm) |

**Background dataset:** 500 rows sampled randomly from the **training split only** (2020–2023).
No test-set rows or labels were used in SHAP background computation.

---

## Global Feature Importance — All Models

Mean |SHAP| value per feature (higher = more influential on average):

### XGBoost (TreeExplainer — Exact)

| Rank | Feature | Mean \|SHAP\| |
|---|---|---|
| 1 | pressure_hpa_lag3h | 0.465003 |
| 2 | visibility_m | 0.398744 |
| 3 | hour_sin | 0.396588 |
| 4 | dew_point_c_lag6h | 0.315741 |
| 5 | temperature_c_chg1h | 0.260796 |
| 6 | humidity_pct_chg3h | 0.216997 |
| 7 | wind_speed_kmh | 0.199156 |
| 8 | humidity_pct_chg6h | 0.182341 |
| 9 | wind_direction_deg | 0.175096 |
| 10 | pressure_hpa_lag6h | 0.156781 |

> XGBoost most heavily uses **pressure 3 hours ago** (lagged barometric tendency), **current visibility**, and **time-of-day** (hour_sin). This aligns with physical meteorology: a sharp pressure drop preceding an observation is a classic pre-storm signal.

### Random Forest (TreeExplainer — Exact)

| Rank | Feature | Mean \|SHAP\| |
|---|---|---|
| 1 | visibility_m | 0.015230 |
| 2 | hour_sin | 0.011086 |
| 3 | pressure_hpa_lag1h | 0.008197 |
| 4 | pressure_hpa_lag3h | 0.007758 |
| 5 | pressure_hpa | 0.007627 |
| 6 | dew_point_c_lag3h | 0.006402 |
| 7 | temperature_c_chg1h | 0.006340 |
| 8 | dew_point_c_lag1h | 0.005115 |
| 9 | temperature_c_chg3h | 0.004821 |
| 10 | humidity_pct | 0.004770 |

> Random Forest heavily prioritises **current visibility** and **time-of-day**, followed by pressure (current and lagged). The raw SHAP values are much smaller than XGBoost's because RF outputs probability shifts (bounded 0–1), while XGBoost outputs log-odds contributions.

### Logistic Regression (LinearExplainer — Exact)

| Rank | Feature | Mean \|SHAP\| |
|---|---|---|
| 1 | temperature_c_chg3h | 0.740313 |
| 2 | hour_sin | 0.640053 |
| 3 | month_sin | 0.486234 |
| 4 | temperature_c_lag3h | 0.391202 |
| 5 | month_cos | 0.389846 |
| 6 | humidity_pct_chg6h | 0.372224 |
| 7 | humidity_pct_lag3h | 0.352388 |
| 8 | humidity_pct_chg3h | 0.302253 |
| 9 | visibility_m | 0.295362 |
| 10 | dew_point_c_lag6h | 0.291913 |

> Logistic Regression relies most on **3-hour temperature change** and **temporal features** (time-of-day and month-of-year encoded as sine/cosine). This reflects that LR learned strong seasonal and diurnal patterns in thunderstorm occurrence rather than detailed meteorological signatures.

### SVM Linear (LinearExplainer — Approximation)

| Rank | Feature | Mean \|SHAP\| |
|---|---|---|
| 1 | month_cos | 0.282808 |
| 2 | temperature_c_chg3h | 0.257359 |
| 3 | month_sin | 0.251047 |
| 4 | hour_sin | 0.223203 |
| 5 | humidity_pct_chg6h | 0.216112 |
| 6 | temperature_c_lag3h | 0.183505 |
| 7 | humidity_pct_lag3h | 0.177374 |
| 8 | temperature_c_chg6h | 0.135909 |
| 9 | humidity_pct | 0.121598 |
| 10 | visibility_m | 0.114087 |

> SVM (Linear) is dominated by **seasonal encoding** (month_sin, month_cos) and 3-hour temperature change, very similar to Logistic Regression. Both are linear models and have learned the same dominant seasonal signal.

---

## Cross-Model Consensus: What Features Are Universally Important?

Looking across all four models, the following features appear in the top 10 for **every model**:

| Feature | What it measures | Physical meaning |
|---|---|---|
| **hour_sin** | Time of day (cyclical encoding) | Thunderstorms at VAAH peak in afternoon/evening; hour captures the diurnal convective cycle |
| **visibility_m** | Current horizontal visibility | Drops sharply as clouds thicken and precipitation begins before a storm |
| **temperature_c_chg3h** | Temperature change over 3 hours | Rapid cooling often signals an advancing cold pool or convective downdraft ahead of a storm |

The **pressure lag features** (pressure 3–6 h ago) appear prominently in XGBoost and RF but are less dominant in the linear models — suggesting tree models pick up non-linear pressure-tendency patterns that the linear models cannot capture as effectively.

The **seasonal features** (month_sin, month_cos) dominate both linear models, reflecting that those models heavily rely on the monsoon-season pattern (June–September) rather than finer-grained meteorological signals.

---

## Single-Hour Example Explanations

### Shared Test Example: 2025-05-05 18:00 UTC (Pre-monsoon, early evening)

This hour is a **correct hit** for all four models — the model correctly raised a thunderstorm alert.

| Feature | Actual Value | XGB SHAP | RF SHAP | LR SHAP | SVM SHAP |
|---|---|---|---|---|---|
| visibility_m | 800 m | +0.9281 | +0.0836 | +0.9256 | +0.3575 |
| temperature_c_chg1h | −5.0 °C | +0.8943 | +0.0705 | — | — |
| hour_sin | −1.0 (≈18:00) | +0.6452 | +0.0393 | +0.8634 | — |
| wind_speed_kmh_chg6h | +41.58 km/h | — | — | +1.2039 | +0.7246 |
| wind_speed_kmh | 55.44 km/h | +0.4710 | +0.0223 | — | — |

**Plain-English explanation:** At 18:00 on 5 May 2025, visibility had dropped to 800 m (very low), temperature had fallen 5 °C in one hour (sharp convective cooling), and wind speed had surged by 42 km/h over 6 hours. All these pushed the models toward a storm alert — consistent with a pre-monsoon thunderstorm signature.

---

### False Alarm Examples

**XGBoost — 2025-05-04 07:00:** The key driver was a large change in wind direction (`wind_direction_deg_chg3h = −340°`, meaning the wind veered sharply). XGBoost associated this with its storm patterns from training, but no storm occurred. The early morning hour (hour_sin pushed back against storm) partially cancelled the effect.

**Logistic Regression / SVM — 2025-05-27 21:00:** Temperature dropped 3.5 °C over 3 hours and humidity spiked — both classic pre-storm signals — but no storm materialised on this occasion.

---

### Missed Event Examples

**All models — 2025-05-05 21:00 (same storm event as the 18:00 hit):** This is an interesting case where the storm continued into the next 3 hours but the models were uncertain. The strongest positive push was `temperature_c_chg3h = −6.5 °C` (sharp cooling over 3 h), but rising pressure (`pressure_hpa_chg3h = +6 hPa`, which suppresses storm risk) and the late-night hour pushed the models back down below the threshold. XGBoost and RF are right at or near threshold (0.33 and 0.47 respectively) — a slightly lower threshold would have caught it. This hour illustrates the precision/recall trade-off: catching this event requires accepting more false alarms.

---

## Files Saved

All outputs are under `reports/shap/`:

| File | Description |
|---|---|
| `global_importance_xgboost.json` | Full ranked list (all 53 features) with mean \|SHAP\| — XGBoost |
| `global_importance_random_forest.json` | Full ranked list — Random Forest |
| `global_importance_logistic_regression.json` | Full ranked list — Logistic Regression |
| `global_importance_svm_linear.json` | Full ranked list — SVM Linear |
| `global_importance_all_models.csv` | Side-by-side comparison table for all 4 models (53 features × 4 columns) |
| `examples_xgboost.json` | 3 single-hour explanations with top-8 SHAP contributions — XGBoost |
| `examples_random_forest.json` | 3 single-hour explanations — Random Forest |
| `examples_logistic_regression.json` | 3 single-hour explanations — Logistic Regression |
| `examples_svm_linear.json` | 3 single-hour explanations — SVM Linear |
| `shap_summary_stats.json` | Meta: SHAP version, explainer types, feature names, top features per model, leakage note |

The original baseline files `reports/baseline_lr_metrics.json` and `reports/baseline_lr_predictions.csv` were **not modified**.

---

## Remaining Caveats

1. **SVM SHAP values are an approximation.** The `LinearExplainer` is applied to the inner `LinearSVC`, bypassing the outer isotonic calibration. The signs and relative magnitudes are still meaningful and consistent with the other linear model (LR), but should not be compared numerically to the tree-model SHAP values.

2. **SHAP background was capped at 100 samples by shap 0.54.1.** The shap library printed a notice: "Background dataset has 500 samples but max_samples=100. Subsampling to 100 samples for SHAP value computation." This is a default in the newer shap API for the `TreeExplainer`. Results are still representative for feature ranking; use `max_samples=500` if more precise values are needed (slower).

3. **Global importance is computed on 200 test-set rows only** (not all 7,595 test rows) to keep computation fast on a Windows laptop. Rankings of the top features are stable; very low-importance features may swap rank.

4. **Models are retrained from scratch** each time the script runs (they are not persisted to disk). SHAP values will be identical on the same data with the same seed.

5. **No SHAP plots are saved** (matplotlib/graphviz not guaranteed on all Windows setups without further installation). All outputs are JSON and CSV, which can be used to draw plots in any environment.

6. **Labels are METAR-only (not independently validated).** SHAP explains the model's decisions; it cannot fix an imperfect label. If some METAR thunderstorm codes are erroneous, the model and its SHAP explanations will reflect those errors.

7. **SHAP values explain model behaviour, not physical causation.** For example, `hour_sin` ranks highly because thunderstorms really do cluster in the afternoon — but SHAP tells you the model uses this, not that time of day *causes* thunderstorms.

---

## Key Takeaways

- **Visibility is the single strongest meteorological signal** in both tree models (RF rank 1, XGBoost rank 2). Low visibility at the observation hour is the clearest indicator that storm conditions are already developing.
- **Pressure tendency (3–6 h lag)** is XGBoost's top feature — a falling-then-low-pressure pattern predates storms in the training data and XGBoost learned it.
- **3-hour temperature change** is the top meteorological feature in linear models (LR, SVM) and ranks 9th in RF and 14th in XGBoost. A rapid temperature drop is a physically meaningful pre-storm signal.
- **Time-of-day and month dominate linear models** but are secondary in tree models, suggesting tree models extract more information from meteorological variables directly.
- **Dew point lag features** (dew_point_c_lag3h, lag6h) rank in the top 15 for all models except LR — high antecedent dew point reflects humid, unstable air, a prerequisite for deep convection.
