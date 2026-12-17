# Baseline Experiment Card — Logistic Regression

| Field | Value |
|---|---|
| **Dataset** | `data\processed\ghcnh_psv_2020_2026_hourly.csv` |
| **Target** | `thunder_next_1h` – 1 if thunderstorm in the *next* 1 hour, 0 if no thunder and every hour in window is observed, NaN otherwise |
| **Target source** | METAR `TS*` codes in `present_weather` and/or WMO codes 95/96/99 |
| **Unclassified hours** | Treated as **unknown** (NaN) – excluded from training/evaluation |
| **Forecast horizon** | 1 hour ahead |
| **Model** | Logistic Regression (`class_weight='balanced'`, `max_iter=1000`) + `StandardScaler` |
| **Features** | 53 total (base + lag-1/3/6h + change-1/3/6h + cyclical time) |
| **Excluded features** | `precipitation_mm`, `wind_gust_kmh` (extreme missingness) |
| **Base feature cols** | `temperature_c, dew_point_c, humidity_pct, pressure_hpa, wind_speed_kmh, wind_direction_deg, visibility_m` |
| **Split type** | Chronological, no shuffle, gap=6h |
| **Train period** | 2020-01-01 – 2024-04-29 (28,991 rows, 324 positives) |
| **Validation period** | 2024-04-29 – 2025-03-25 (6,207 rows, 76 positives) |
| **Test period** | 2025-03-25 – 2026-05-27 (6,208 rows, 91 positives) |
| **Class imbalance (test)** | 67.2:1 (negative:positive) |

## Test-set Results

| Metric | LR Baseline | Naive (all-negative) |
|---|---|---|
| Precision | 0.055 | 0.000 |
| Recall | 0.890 | 0.000 |
| F1 | 0.104 | 0.000 |
| PR-AUC | 0.281 | — |
| False alarms | 1386 | 0 |
| Missed events | 10 | 91 |

### Confusion Matrix (test set)
```
                Predicted 0   Predicted 1
Actual 0 (no TS)       4731        1386   ← false alarms
Actual 1 (TS)            10          81   ← hits
```

## Class Imbalance Explanation
Thunderstorms at Ahmedabad are rare events. In the test set, the negative:positive
ratio is approximately **67:1**. This means a naive classifier that always
predicts "no thunderstorm" achieves ~98.5% accuracy while missing every storm.
`class_weight='balanced'` was used to up-weight the minority class during training.
Precision, recall, F1, and PR-AUC are the appropriate metrics — not accuracy.

## Caveats and Next Steps
- Target is derived from METAR codes only; independent cross-validation with lightning
  or IMD data has **not** been performed yet.
- Linear model: may not capture non-linear pre-storm thermodynamic signals.
- Next step: Random Forest / XGBoost + SHAP feature importance.
- Consider: longer lag windows (12h, 24h), pressure tendency features, dewpoint depression.

## Commands Used
```
# Activate virtual environment first
.venv\Scripts\activate

# Run experiment
python scripts/run_baseline.py 2>&1 | tee reports/baseline_lr_run.log
```
