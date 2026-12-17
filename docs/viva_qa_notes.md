# Viva / Defense Q&A Notes — Thunderstorm Forecasting M.Tech

> [!NOTE]
> These notes are grounded strictly in verified code and real computed JSON/CSV outputs from
> `reports/model_comparison_metrics.json`, `reports/step4_threshold_analysis.json`,
> `reports/step3_persistence_ci_events.json`, `reports/v2_vs_v1_comparison.json`, `models/`, and `reports/shap/`.
> State uncertainties and unvalidated limitations honestly — never fabricate answers.

---

## Section 1 — Data, Labels, and Hit Definitions

**Q1. What exactly counts as a "positive hit" in this study, and are the labels independently validated?**

A positive hit (true positive) means the model **correctly predicted thunderstorm occurrence in the next hour (`t + 1 h`)**, where the target `thunder_next_1h[t]` is derived solely from NOAA GHCNh METAR `present_weather` `TS*` codes for station INMU0020507 (Ahmedabad Airport / VAAH).
These METAR-derived thunderstorm labels are **not yet independently validated against IMD station logs or lightning network data** — this is clearly disclosed throughout the report, dashboard, exported model metadata, and viva notes, with a 40-row deterministic spot-check sample generated in `reports/label_validation_spot_check_sample.csv`.

**Q2. Why did you use METAR `present_weather` codes instead of IMD official records?**

NOAA GHCNh provides continuous hourly METAR observations for 2020–2026 in machine-readable format, whereas hourly IMD synoptic/lightning archives were not publicly available at matching resolution. METAR `TS*` tokens are internationally standardised aviation observations recorded by airport observers, serving as a candidate label pending external verification.

**Q3. Why mark missing `present_weather` or missing hours as `NaN` instead of `0`?**

An unobserved hour means no report was recorded — not confirmed clear weather. Assuming missing hours equal `0` injects false negatives during outages (e.g., 2025-08-30 to 2025-09-02) and distorts metrics. All pipeline functions keep unknowns as `NaN` and exclude them before training/evaluation.

**Q4. Why is rain excluded from the thunderstorm target?**

Rain/drizzle often occurs without thunder at Ahmedabad. Treating rain (`RA`, `DZ`, `SH`) as thunderstorm would corrupt the rare storm label with non-convective precipitation. `targets.assert_no_rain_as_target()` explicitly rejects rain columns as targets.

**Q5. How many thunderstorm hours and storm spells exist in the dataset, and what is the split?**

The `2020-01-01` to `2026-10-18` (IST) regular hourly grid (`59,573` rows) has `667` positive target hours (`57,950` negative, `956` unknown). After feature engineering and `dropna()` under Option A / Model v2 (`46,046` rows total):
- **Train (`2020–2023`):** `26,855` rows, `324` positive hours (`81.9 : 1` neg:pos)
- **Validation (`2024`):** `6,965` rows, `76` positive hours (`90.6 : 1`)
- **Test (`2025-01-01` to `2026-10-18`, 6-h gap):** `12,224` rows, `199` positive hours (`91` in 2025, `108` in 2026; `60.4 : 1`), forming **`67` contiguous storm spells** (`quiet_hours = 3 h`).

---

## Section 2 — Option A (`visibility_m` Exclusion) & Model v2 (`50` Features)

**Q6. Why did you exclude `visibility_m` (Option A: `53 -> 46` features)?**

`reports/fix_step1_visibility_audit.md` showed `visibility_m` goes 67–97 % missing from April–October 2026 in NOAA GHCNh data (consistent with a reporting/CAVOK shift around March 2026), while other sensors stay intact. Keeping `visibility_m` caused `dropna()` to erase almost all data after `2026-05-27` (`91` positives total, zero 2026 monsoon). Removing `visibility_m` and its 6 derivatives retained `5,890` rows in 2026 and restored full 2026 monsoon evaluation (`199` positives through `2026-10-18`).

**Q7. What changed between Option A v1 (`46` features) and Model v2 (`50` features), and is Model v2 free of leakage?**

Model v2 keeps all `46` Option A features and adds `4` causal issue-time thunder features known at or before forecast origin `t` (`<= t`): `thunder_now`, `thunder_lag1h`, `thunder_lag3h`, and `hours_since_last_thunder` (capped at `168` h). Because issue-time weather at `<= t` is operationally available alongside 1-hour persistence before predicting `t + 1 h`, `assert_no_target_leakage(..., allow_issue_time_thunder=True)` deliberately permits these 4 columns while still banning `thunder_next_*`, `target_*`, raw `thunder`, and `present_weather`. Automated unit tests (`tests/test_v2_issue_time_features.py`) prove mutating any data `> t` never changes features at `<= t`.

**Q8. How else did you prevent leakage across training, validation, test, and deployment?**

1. `SimpleImputer` and `StandardScaler` fit strictly on `2020–2023` training data (exported inside each `.joblib` pipeline).
2. `6`-hour buffer gap between chronological splits.
3. Thresholds (`max_f1`, `recall_ge70`, `precision_ge50`) chosen strictly on `2024` validation PR curve.
4. `predict.py` never refits scalers/imputers and slices `history_df <= issue_time`.

---

## Section 3 — Persistence Comparison, Event Metrics & Confidence Intervals

**Q9. How do Option A v1 (`46` feat) and Model v2 (`50` feat) compare against 1-hour Persistence (`thunder[t]`)?**

On the exact same `12,224`-row test set (`199` positive hours, `67` spells, `max_f1` threshold):
- **Persistence (`thunder[t]`):** Hour `F1 = 0.662` `[0.594, 0.710]` (`P=0.665, R=0.658, FA=66, Missed=68`); Event `F1 = 0.682` `[0.556, 0.768]` (`45/67` spells); **Onset Hit Rate = `0.045`** (`3/67`).
- **Option A v1 (no thunder features):** `PR-AUC = 0.196–0.240`, Hour `F1 = 0.196–0.256` (`RF` highest `F1 = 0.256`, `PR-AUC = 0.240`, best **`OnsetR = 0.075`**, `5/67`).
- **Model v2 (`50` features):** Every classifier jumped by `~+0.30` in PR-AUC (`0.522–0.543`):
  - **Random Forest v2:** `P=0.665, R=0.658, F1 = 0.662` `[0.594, 0.710]`, **`PR-AUC = 0.543`** `[0.428, 0.642]`, Event `F1 = 0.682` (`45/67`), `OnsetR = 0.045`.
  - **Logistic Regression v2:** `F1 = 0.603` `[0.534, 0.655]`, `PR-AUC = 0.532`, Event `F1 = 0.638`.
  - **SVM (Linear) v2:** `F1 = 0.585` `[0.503, 0.648]`, `PR-AUC = 0.522`, Event `F1 = 0.607`, **`OnsetR = 0.060`** (`4/67`).
  - **XGBoost v2:** `F1 = 0.583` `[0.513, 0.638]`, `PR-AUC = 0.522`, Event `F1 = 0.651`.

**Q10. Why didn't Model v2 beat Persistence on `max_f1`, and why did RF v2's onset hit rate drop from 7.5% to 4.5%?**

Storms average `2.97` hours per spell, so persistence already scores `131` continuation hits (`FA = 66`). When `thunder_now` is included, RF v2 essentially converges to persistence at its `max_f1` threshold (`0.501`) — matching `F1 = 0.662` — while raising the decision threshold high enough (`0.321 -> 0.501`) to prune surface-precursor alerts when `thunder_now == 0`. That trades off weak onset alerts in favor of continuation precision. However, RF v2 adds genuine probabilistic value (`PR-AUC = 0.543`): at `recall_ge70` (`thr = 0.134`), RF v2 catches `76.4%` (`152/199`) of storm hours with `485` FA — cutting false alarms by **59%** vs. RF v1 (`1,187` FA at `64.8%` recall).

**Q11. Why are the 95% block-bootstrap confidence intervals still relatively wide?**

With `67` independent contiguous storm spells across `625` event-preserving calendar-day blocks, block bootstrap (`1,000` replicates, `seed=42`) preserves within-day and within-spell correlation rather than pretending `12,224` hours are independent. Confidence intervals accurately show uncertainty (`±0.05–0.10` around F1/PR-AUC) and overlapping intervals among ML models.

**Q12. Why use `LinearSVC` + isotonic `CalibratedClassifierCV` instead of RBF-kernel SVC?**

RBF-SVC scales poorly ($O(n^2)$) on `26,855` training rows on a Windows laptop, whereas `LinearSVC` is $O(n)$ and isotonic calibration converts margins to calibrated probabilities for PR-AUC and threshold tuning.

---

## Section 4 — SHAP, Deployment & Future Work

**Q13. What are the top SHAP drivers in Model v2, and do they make physical sense?**

Yes. Across `reports/shap/`:
- **Random Forest v2:** `hours_since_last_thunder` (`0.0147`), `thunder_now` (`0.0105`), `hour_sin` (`0.0073`), `pressure_hpa_lag3h` (`0.0064`), `dew_point_c_lag1h` (`0.0050`).
- **XGBoost v2:** `hour_sin` (`0.4006`), `hours_since_last_thunder` (`0.3306`), `pressure_hpa_lag3h` (`0.2981`), `pressure_hpa_lag1h` (`0.2330`), `humidity_pct_chg6h` (`0.2285`).
The trees combine active-storm persistence (`thunder_now`, `hours_since_last_thunder`) with diurnal timing (`hour_sin`), antecedent pressure tendency, and moisture buildup (`humidity_pct_chg6h`, `dew_point_c_lag1h`).

**Q14. How are the models packaged and served without retraining?**

`scripts/export_models.py` saves pre-fitted atomic `Pipeline([imputer, estimator])` files under `models/v2_*.joblib` (`max_abs_diff = 0.0` vs. saved test CSVs) with `_metadata.json` files. `src/thunderstorm/future/predict.py` validates 7+ hour inputs strictly without refitting, and the Streamlit dashboard's `"🔮 Predict"` tab loads the exported `.joblib` files once via `@st.cache_resource`.

**Q15. Is this system ready for operational weather warnings at Ahmedabad Airport?**

**No.** It is strictly an M.Tech research prototype. Operational readiness requires: (1) independent validation of METAR `TS*` labels against IMD and lightning stroke records, (2) a dedicated onset-only (`thunder_now == 0`) storm initiation model with ERA5 upper-air instability (CAPE/LI/shear), radar, or satellite inputs so ML surpasses persistence, and (3) multi-station calibration.
