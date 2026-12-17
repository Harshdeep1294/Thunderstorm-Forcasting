# Multi-horizon experiment — current status

Dataset: NOAA GHCNh processed hourly observations for Ahmedabad Airport.
Train years: 2020–2023; validation: 2024; test: 2025–2026.
Target: at least one source-coded thunderstorm candidate in the next 1, 3, or 6 hours.
Models trained in this run: Random Forest only. Thresholds selected on validation data.

| Horizon | Random Forest F1 | Persistence F1 | Random Forest PR-AUC |
|---:|---:|---:|---:|
| 1 hour | 0.6479 | 0.6479 | 0.5280 |
| 3 hours | 0.4949 | 0.4991 | 0.4123 |
| 6 hours | 0.3883 | 0.3943 | 0.3903 |

Interpretation:
- The Random Forest did not beat the persistence baseline on F1 at any horizon in this run.
- The result is still useful: it establishes a reproducible multi-horizon baseline and shows that longer horizons are harder.
- Do not claim the new models outperform persistence.
- Labels are source-coded candidate thunderstorm reports, not independently validated ground truth.
- These are historical test-set results, not current weather forecasts.
- The current Streamlit prediction panel remains the original 1-hour Model v2 panel; the 3h/6h models are trained experiment artifacts and need a later dashboard integration step.

To reproduce:
`python scripts/train_multi_horizon.py --models random_forest`
