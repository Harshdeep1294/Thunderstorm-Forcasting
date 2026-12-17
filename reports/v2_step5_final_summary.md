# Model v2 Step 5 Final Summary: SHAP Outputs, Documentation Alignment, Tests, and Packaging

> **Research Disclaimer:** This repository is an **M.Tech research prototype** developed and evaluated exclusively on historical NOAA GHCNh hourly surface observations for station `INMU0020507` (Ahmedabad Airport, VAAH; 2020–2026-10-18) targeting a `t + 1 h` thunderstorm occurrence horizon. Thunderstorm labels are derived solely from METAR `TS*` weather-code reports and have not been independently validated against IMD station registers or lightning detection networks. This system is **not operationally validated** and must not be used for live weather forecasting, aviation, or safety-critical decisions.

---

## 1. Model v2 SHAP Output Verification & Refresh

An audit of `reports/shap/` showed that global importance files (`global_importance_*.json`, `global_importance_all_models.csv`, `shap_summary_stats.json`) were updated for Model v2 (`50` features, generated `2026-12-07`), whereas the four `examples_*.json` files still reflected Option A v1 (`2026-11-28`, `46` features).

- Created and ran [scripts/refresh_v2_shap_examples.py](file:///d:/thunderstorm_project/scripts/refresh_v2_shap_examples.py) against the fitted `models/v2_*.joblib` pipelines.
- Regenerated all four Model v2 case-study explanation files (`50` features):
  - `reports/shap/examples_logistic_regression.json`: `correct_hit@2025-05-05T19:00`, `false_alarm@2025-05-07T06:00`, `missed_event@2025-05-05T18:00`
  - `reports/shap/examples_random_forest.json`: `correct_hit@2025-05-05T19:00` (`prob=0.9543`, `thr=0.5013`; top SHAP: `thunder_now +0.342752`, `hours_since_last_thunder +0.287292`, `temperature_c_chg3h +0.03944`), `false_alarm@2025-05-06T01:00` (`prob=0.7733`, `thr=0.5013`; top SHAP: `thunder_now +0.340306`, `hours_since_last_thunder +0.303388`, `thunder_lag1h +0.059662`), `missed_event@2025-05-05T18:00` (`prob=0.3467`, `thr=0.5013`; top SHAP: `temperature_c_chg1h +0.063122`, `hour_sin +0.021898`, `wind_speed_kmh +0.01963`)
  - `reports/shap/examples_svm_linear.json`: `correct_hit@2025-05-05T19:00`, `false_alarm@2025-05-07T06:00`, `missed_event@2025-05-05T18:00`
  - `reports/shap/examples_xgboost.json`: `correct_hit@2025-05-05T19:00` (`prob=0.9698`, `thr=0.5578`; top SHAP: `thunder_now +3.524393`, `hours_since_last_thunder +3.377684`, `temperature_c_chg1h +0.558723`), `false_alarm@2025-05-06T01:00`, `missed_event@2025-05-05T18:00`
- Verified global Model v2 mean absolute SHAP top rankings (`reports/shap/global_importance_*.json`):
  - **Random Forest:** `hours_since_last_thunder` (`0.0147`), `thunder_now` (`0.0105`), `hour_sin` (`0.0073`), `pressure_hpa_lag3h` (`0.0064`), `dew_point_c_lag1h` (`0.0050`), `pressure_hpa_lag1h` (`0.0045`)
  - **XGBoost:** `hour_sin` (`0.4006`), `hours_since_last_thunder` (`0.3306`), `pressure_hpa_lag3h` (`0.2981`), `pressure_hpa_lag1h` (`0.2330`), `humidity_pct_chg6h` (`0.2285`), `temperature_c_chg1h` (`0.2214`)
  - **Logistic Regression:** `month_cos` (`0.6584`), `month_sin` (`0.6554`), `hour_sin` (`0.4819`), `hours_since_last_thunder` (`0.4617`), `dew_point_c_lag6h` (`0.3552`), `temperature_c_chg1h` (`0.3549`)
  - **Linear SVM:** `month_cos` (`0.3095`), `month_sin` (`0.2330`), `hours_since_last_thunder` (`0.2010`), `humidity_pct_chg6h` (`0.1367`), `hour_sin` (`0.1279`), `dew_point_c_lag6h` (`0.1160`)

---

## 2. Threshold & Documentation Alignment

Aligned dashboard captions and project documentation with the computed Model v2 (`50` features) JSON/CSV artifacts (and preserved Option A v1 `46`-feature comparison context where referenced):

- [app/streamlit_app.py](file:///d:/thunderstorm_project/app/streamlit_app.py): Updated missing-report captions in Tabs 5, 6, and 7 to reference `scripts/train_v2_pipeline.py`, and updated the Tab 6 seasonal breakdown caption to state `"Model v2 test split (50 features: Option A + 4 issue-time thunder features) spans 2025-01-01 to 2026-10-18 (12,224 hours; 199 positive hours: 91 in 2025, 108 in 2026)."`
- [docs/mtech_report_outline.md](file:///d:/thunderstorm_project/docs/mtech_report_outline.md), [docs/presentation_slide_outline.md](file:///d:/thunderstorm_project/docs/presentation_slide_outline.md), [docs/viva_qa_notes.md](file:///d:/thunderstorm_project/docs/viva_qa_notes.md), [README.md](file:///d:/thunderstorm_project/README.md), and [reports/PROJECT_STATUS.md](file:///d:/thunderstorm_project/reports/PROJECT_STATUS.md): Updated metrics, feature counts (`50` Model v2 vs `46` Option A v1), data splits (`2020–2023` train / `2024` validation / `2025-01-01` to `2026-10-18` held-out test), persistence baseline comparison, onset detection behavior, SHAP drivers, and research disclaimers.
- Verified Step 4 Random Forest threshold operating points (`reports/step4_threshold_analysis.json`):
  - `max_f1` (`thr=0.50134`): `Precision=0.665`, `Recall=0.6583`, `F1=0.6616`, `PR-AUC=0.5431`, `FA=66`, `Missed=68`, `TP=131`, `TN=11959`
  - `recall_ge70` (`thr=0.133855`): `Precision=0.2386`, `Recall=0.7638`, `F1=0.3636`, `PR-AUC=0.5431`, `FA=485`, `Missed=47`, `TP=152`
  - `precision_ge50` (`thr=0.312375`): `Precision=0.6291`, `Recall=0.6734`, `F1=0.6505`, `PR-AUC=0.5431`, `FA=79`, `Missed=65`, `TP=134`
  - Seasonal `max_f1` (`Winter`: `0` pos, `0 FA`; `Pre-monsoon`: `33` pos, `P=0.6667`, `R=0.6667`, `F1=0.6667`, `11 FA`; `Monsoon`: `164` pos, `P=0.6667`, `R=0.6585`, `F1=0.6626`, `54 FA`; `Post-monsoon`: `2` pos, `P=0.5`, `R=0.5`, `F1=0.5`, `1 FA`).

---

## 3. Full Test Suite Verification

Executed after all code, SHAP, and documentation updates:

```text
.venv\Scripts\python.exe -m pytest tests -v --tb=short
168 passed in 14.89s
```

(`0` failed, `0` skipped.)

---

## 4. Protected Files Verification

Confirmed untouched:
- `reports/baseline_lr_metrics.json`: `3,204` bytes (`20-10-2026 06:55 PM`)
- `reports/baseline_lr_predictions.csv`: `197,990` bytes (`20-10-2026 06:55 PM`)
- `data/raw/`: `ahmedabad_vaah_ghcnh_hourly.csv` (`15,907,120` bytes) and `GHCNh_INMU0020507_2020.psv` through `GHCNh_INMU0020507_2026.psv` (7 `.psv` files intact).

---

## 5. Clean Archive Packaging

Built and verified `D:\thunderstorm_project_v2_final.zip` (excluding `.venv`, `__pycache__`, `.pytest_cache`, and `.bak` files):

```text
ZIP_V2_OK files=147 listed=147 bytes=11862413 excluded_leaks=0
```

*(Note: this summary file `reports/v2_step5_final_summary.md` was written after verifying the `147`-file archive so that the verified archive statistics could be recorded accurately without altering the verified zip contents.)*
