# Step 3 Experiment Card — Multi-Model Comparison

| Field | Value |
|---|---|
| **Dataset** | `data\processed\ghcnh_psv_2020_2026_hourly.csv` |
| **Target** | `thunder_next_1h` — 1 if thunderstorm in the next 1 h, 0 if clear & observed, NaN if unobserved |
| **Target source** | METAR TS* codes in `present_weather` (candidate label) |
| **Unobserved hours** | Treated as **unknown** (NaN) — excluded; never assumed negative |
| **Rain used as target?** | **No** — rain codes are explicitly excluded |
| **Forecast horizon** | 1 hour ahead |
| **Split strategy** | Calendar-year chronological (train 2020–2023, val 2024, test 2025–2026) |
| **Train period** | 2020-01-01 – 2023-12-31 (26,855 rows, 324 positives) |
| **Val period** | 2024-01-01 – 2024-12-31 (6,964 rows, 76 positives) |
| **Test period** | 2025-01-01 – 2026-05-27 (7,595 rows, 91 positives) |
| **Features** | 53 total (base + lag-1/3/6 h + change-1/3/6 h + cyclical time) |
| **Imputer** | Mean imputer fitted on training split only |
| **Threshold selection** | Best F1 on validation PR curve; test set touched once |
| **Best model (PR-AUC)** | **random_forest** |

## Test-set Results

| Model | Precision | Recall | F1 | PR-AUC | False alarms | Missed events |
|---|---|---|---|---|---|---|
| logistic_regression | 0.287 | 0.319 | 0.302 | 0.279 | 72 | 62 |
| random_forest | 0.833 | 0.220 | 0.348 | 0.363 | 4 | 71 |
| svm_linear | 0.630 | 0.187 | 0.288 | 0.284 | 10 | 74 |
| xgboost | 0.386 | 0.297 | 0.335 | 0.280 | 43 | 64 |
| naive_all_negative | 0.000 | 0.000 | 0.000 | 0.012 | 0 | 91 |


## Model Notes

- **Logistic Regression** — linear baseline with StandardScaler + balanced weights.
- **Random Forest** — 300 trees, sqrt features, min 5 samples/leaf, n_jobs=1 (Windows-safe).
- **SVM (Linear)** — LinearSVC + isotonic calibration (fast O(n), replaces O(n²) RBF-SVC).
- **XGBoost** — histogram boosting, 300 trees, scale_pos_weight=82, n_jobs=1.

## Caveats

- Label is METAR-only; not cross-validated against IMD/lightning records.
- Pre-storm profiles used for feature design were computed on full dataset (incl. test period) — soft analyst leakage; documented in `docs/baseline_evaluation_plan.md`.
- Models are not persisted; re-run `scripts/train_all_models.py` to regenerate.

## Commands

```
.venv\Scripts\activate
python scripts/train_all_models.py
```
