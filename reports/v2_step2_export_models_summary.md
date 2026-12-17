# Model v2 Export Summary — Serialized Pipelines & Metadata (`models/`)

**Date:** 2026-12-07
**Script:** `scripts/export_models.py` (`random_state=42`)
**Protected files untouched:** `data/raw/`, `reports/baseline_lr_metrics.json`, `reports/baseline_lr_predictions.csv` (`20-10-2026 06:55 PM`)

> [!IMPORTANT]
> **Research Prototype Disclaimer:** All exported models under `models/` are research prototypes
> evaluated on historical NOAA GHCNh data for station **INMU0020507 (Ahmedabad Airport, VAAH)**.
> Positive hits predict thunderstorm occurrence in the next hour (`t + 1 h`) using METAR `TS*`
> labels not yet independently validated against IMD or lightning network data. **NOT operationally
> validated for real-world weather forecasting.**

---

## 1. Exported Artifacts (`models/`)

Every exported `.joblib` file is an atomic `scikit-learn` `Pipeline([("imputer", SimpleImputer(strategy="mean")), ("estimator", estimator)])` fitted strictly on the **training split (`2020-01-01` to `2023-12-31`, `26,855` rows)** using `random_state=42`. Logistic Regression and Linear SVM additionally embed `StandardScaler` inside their estimator pipeline (also fit strictly on training data).

| Model | Pipeline File (Size) | Metadata JSON | Max `|Δ prob|` vs. Saved CSV |
|---|---|---|---:|
| Logistic Regression | `models/v2_logistic_regression.joblib` (`2,635` B) | `models/v2_logistic_regression_metadata.json` (`3,502` B) | `0.0` |
| Random Forest | `models/v2_random_forest.joblib` (`3,105,288` B) | `models/v2_random_forest_metadata.json` (`3,491` B) | `0.0` |
| SVM (Linear) | `models/v2_svm_linear.joblib` (`5,218` B) | `models/v2_svm_linear_metadata.json` (`3,483` B) | `0.0` |
| XGBoost | `models/v2_xgboost.joblib` (`324,400` B) | `models/v2_xgboost_metadata.json` (`3,480` B) | `0.0` |
| Manifest | — | `models/v2_manifest.json` (`1,513` B) | — |

---

## 2. Metadata Verification

Each `v2_{model}_metadata.json` records:
- **Ordered feature list (`n_features = 50`):** Exact 46 Option A features (`visibility_m` excluded) + 4 issue-time thunder features (`thunder_now`, `thunder_lag1h`, `thunder_lag3h`, `hours_since_last_thunder`).
- **Forecast horizon:** `"1h ahead (t + 1h)"` (`horizon_h = 1`, `target_column = "thunder_next_1h"`).
- **Split & gap configuration (`calendar_year`, `gap_hours = 6`):**
  - **Train:** `2020-01-01` to `2023-12-31` (`26,855` rows, `324` positives)
  - **Validation:** `2024-01-01` to `2024-12-31` (`6,965` rows, `76` positives)
  - **Test:** `2025-01-01` to `2026-10-18` (`12,224` rows, `199` positives)
- **Library versions:** `python 3.14.3`, `scikit-learn 1.9.1`, `xgboost 3.4.1`, `shap 0.54.1`, `pandas 3.0.6`, `numpy 2.4.6`, `joblib 1.6.0`.
- **Research-prototype & unvalidated-label disclaimer.**

### Validation-Selected Thresholds (`2024` Val Split Only) & Reproduced Test Metrics

| Model | `max_f1` Thr | `recall_ge70` Thr | `precision_ge50` Thr | Reproduced Test (`max_f1`) |
|---|---:|---:|---:|---|
| Logistic Regression | `0.973819` | `0.652502` | `0.950043` | `P=0.6627, R=0.5528, F1=0.6027, PR-AUC=0.5319` (`FA=56, Miss=89`) |
| Random Forest | `0.501340` | `0.133855` | `0.312375` | `P=0.6650, R=0.6583, F1=0.6616, PR-AUC=0.5431` (`FA=66, Miss=68`) |
| SVM (Linear) | `0.217044` | `0.037630` | `0.194729` | `P=0.6407, R=0.5377, F1=0.5847, PR-AUC=0.5223` (`FA=60, Miss=92`) |
| XGBoost | `0.557791` | `0.023661` | `0.255815` | `P=0.6522, R=0.5276, F1=0.5833, PR-AUC=0.5216` (`FA=56, Miss=94`) |

---

## 3. Pytest Verification Output (Observed)

Added `tests/test_exported_models.py` (`8` tests across all 4 models) verifying metadata schema/versions and confirming that reloading each `.joblib` pipeline reproduces `reports/model_comparison_predictions/{model}_predictions.csv` (`max_diff <= 1e-4`, observed `0.0`) and exact binary `y_pred` arrays.

```
.venv\Scripts\python.exe -m pytest tests -v --tb=short
============================= test session starts =============================
platform win32 -- Python 3.14.3, pytest-9.1.1, pluggy-1.7.0 -- D:\thunderstorm_project\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: D:\thunderstorm_project
plugins: anyio-4.15.1
collecting ... collected 150 items
...
============================= 150 passed in 8.72s =============================
```
