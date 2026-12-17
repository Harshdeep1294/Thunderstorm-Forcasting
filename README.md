# Thunderstorm Forecasting — Ahmedabad Airport (M.Tech Research Prototype)

**Title:** Machine Learning-Based Short-Term Thunderstorm Occurrence Forecasting Using Multivariate Meteorological and Temporal Features  
**Station:** `INMU0020507` — Sardar Vallabhbhai Patel International Airport (`VAAH`), Ahmedabad, India  
**Data:** NOAA NCEI Global Historical Climatology Network — Hourly (GHCNh) PSV records, `2020-01-01` to `2026-10-18` (IST)

> [!IMPORTANT]
> **RESEARCH PROTOTYPE ONLY — NOT FOR OPERATIONAL USE.**
> All models forecast experimental 1-hour-ahead (`t + 1 h`) thunderstorm occurrence using
> METAR `present_weather` (`TS*`) candidate labels that are **not yet independently validated
> against IMD or lightning network data**. Never use this tool for aviation, weather warnings,
> or safety-critical decisions.

---

## 1. Quick Start (Windows `.venv`, Python 3.14 / 3.11+)

```powershell
cd D:\thunderstorm_project
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Run full test suite (expected: 168 passed)
.venv\Scripts\python.exe -m pytest tests -v

# Launch 11-tab interactive Streamlit dashboard (uses exported Model v2 in models/)
.venv\Scripts\streamlit.exe run app/streamlit_app.py
```

---

## 2. Project Stages & Key Findings (All Verified in `reports/`)

### A. Preserved Original Baseline (`scripts/run_baseline.py`)
- Preserved untouched in `reports/baseline_lr_metrics.json` and `reports/baseline_lr_predictions.csv` (fraction split, 53 features, high-recall `P=0.055`, `R=0.890`, `F1=0.104`, `PR-AUC=0.281`).

### B. Option A Audit (`reports/fix_step1_visibility_audit.md`)
- `visibility_m` becomes **67–97 % missing in Apr–Oct 2026** in NOAA GHCNh (reporting/CAVOK shift), truncating the test set at `2026-05-27` (`91` positives, no 2026 monsoon).
- Excluding `visibility_m` and its 6 lag/change derivatives (**Option A v1**, `46` features) retains `46,046` rows after `dropna()` and extends held-out test coverage to **`2025-01-01` – `2026-10-18` (`12,224` hours, `199` positive hours, `67` contiguous storm spells)**.

### C. Model v2 (`50` Features) vs. Option A v1 (`46` Features) vs. 1-h Persistence
*(Same chronological split: Train `2020–2023` [`26,855` rows, `324` pos], Val `2024` [`6,965` rows, `76` pos], Test `2025–2026-10-18` [`12,224` rows, `199` pos, `67` spells]; `gap_hours=6`; `random_state=42`; thresholds tuned strictly on `2024` validation.)*

Model v2 keeps the `46` Option A features and adds **4 causal issue-time thunder features (`<= t`)**: `thunder_now`, `thunder_lag1h`, `thunder_lag3h`, and `hours_since_last_thunder` (capped at `168` h), permitted deliberately by `assert_no_target_leakage(..., allow_issue_time_thunder=True)`.

| Model | Ver | Hour P | Hour R | Hour F1 `[95% CI]` | PR-AUC `[95% CI]` | Event F1 `[95% CI]` | Onset Hit Rate |
|---|---|---:|---:|---|---|---|---:|
| **Persistence** (`thunder[t]`) | Binary | `0.665` | `0.658` | **`0.662`** `[0.594, 0.710]` | N/A *(binary)* | **`0.682`** `[0.556, 0.768]` | `0.045` (`3/67`) |
| Logistic Regression | v1 (`46`) | `0.394` | `0.131` | `0.196` `[0.114, 0.282]` | `0.200` `[0.131, 0.293]` | `0.346` `[0.220, 0.474]` | `0.045` (`3/67`) |
| Logistic Regression | **v2** (`50`) | `0.663` | `0.553` | **`0.603`** `[0.534, 0.655]` | **`0.532`** `[0.439, 0.612]` | `0.638` `[0.500, 0.726]` | `0.045` (`3/67`) |
| Random Forest | v1 (`46`) | `0.326` | `0.211` | `0.256` `[0.154, 0.361]` | `0.240` `[0.138, 0.354]` | `0.302` `[0.196, 0.396]` | **`0.075`** (`5/67`) |
| **Random Forest** | **v2** (`50`) | `0.665` | `0.658` | **`0.662`** `[0.594, 0.710]` | **`0.543`** `[0.428, 0.642]` | **`0.682`** `[0.556, 0.768]` | `0.045` (`3/67`) |
| SVM (Linear) | v1 (`46`) | `0.406` | `0.141` | `0.209` `[0.126, 0.294]` | `0.199` `[0.129, 0.293]` | `0.336` `[0.230, 0.453]` | `0.045` (`3/67`) |
| SVM (Linear) | **v2** (`50`) | `0.641` | `0.538` | **`0.585`** `[0.503, 0.648]` | **`0.522`** `[0.432, 0.601]` | `0.607` `[0.477, 0.705]` | `0.060` (`4/67`) |
| XGBoost | v1 (`46`) | `0.422` | `0.151` | `0.222` `[0.117, 0.331]` | `0.196` `[0.117, 0.291]` | `0.294` `[0.174, 0.404]` | `0.060` (`4/67`) |
| XGBoost | **v2** (`50`) | `0.652` | `0.528` | **`0.583`** `[0.513, 0.638]` | **`0.522`** `[0.412, 0.615]` | `0.651` `[0.529, 0.735]` | `0.030` (`2/67`) |
| Naïve (all-negative) | — | `0.000` | `0.000` | `0.000` `[0.000, 0.000]` | `0.016` `[0.011, 0.022]` | `0.000` `[0.000, 0.000]` | `0.000` (`0/67`) |

*(Source: `reports/v2_vs_v1_comparison.json`; `1,000`-replicate block bootstrap across `625` event-preserving calendar-day blocks, `seed=42`.)*

### Honest Takeaways
- **Model v2 vs. v1:** Adding `<= t` issue-time thunder features boosts `PR-AUC` from `0.196–0.240` to `0.522–0.543`, and at `recall_ge70` (`thr=0.134`), **Random Forest v2** reaches `76.4%` recall with `485` false alarms (59 % fewer FA than RF v1's `1,187` FA).
- **Persistence vs. ML:** Random Forest v2 matches persistence (`F1 = 0.662`, `Event F1 = 0.682`), while none of the ML models surpass persistence on headline `max_f1`. Because storms average ~3 h per spell, optimizing `max_f1` prioritizes `thunder_now == 1` continuation and lowers onset detection (`4.5%` RF v2 vs. `7.5%` RF v1).

---

## 3. Repository Structure

```
thunderstorm_project/
├── app/
│   ├── streamlit_app.py                # 11-tab dashboard including interactive "Predict" tab
│   └── predict_helpers.py              # Dataset search, 4-anchor manual form, CSV template, optional IEM live fetch
├── data/
│   ├── raw/                            # Untouched NOAA CSV + 7 annual INMU0020507 .psv files (2020–2026)
│   └── processed/ghcnh_psv_2020_2026_hourly.csv
├── docs/                               # Report outline, slide outline, viva Q&A, label validation guide
├── models/                             # Exported Model v2 joblib pipelines, _metadata.json files, v2_manifest.json
├── reports/
│   ├── baseline_lr_*                   # Preserved original baseline (untouched)
│   ├── option_a_v1_*                   # Archived Option A v1 (46-feature) reports & predictions
│   ├── model_comparison_metrics.json   # Active Model v2 + Persistence + Naive metrics
│   ├── step3_persistence_ci_events.json# Hour, event, onset, and 95% block-bootstrap CIs
│   ├── step4_threshold_analysis.json   # Validation-tuned operating points & seasonal/yearly breakdowns
│   ├── v2_vs_v1_comparison.json        # Side-by-side Option A v1 vs. Model v2 comparison
│   ├── shap/                           # Model v2 global SHAP rankings & single-hour examples
│   └── label_validation_spot_check_sample.csv  # 40 deterministic rows for manual IMD/lightning audit
├── scripts/
│   ├── train_v2_pipeline.py            # Reproducible Model v2 training, eval, CIs, and SHAP
│   ├── export_models.py                # Fits/exports atomic joblib pipelines + metadata JSONs
│   ├── refresh_v2_shap_examples.py     # Refreshes reports/shap/examples_*.json from exported models
│   ├── sample_events_for_spot_check.py # Builds deterministic manual validation CSV
│   └── run_baseline.py                 # Original LR baseline script (kept intact)
├── src/thunderstorm/
│   └── future/                         # targets.py, features.py, models.py, evaluation.py, predict.py
└── tests/                              # 168 pytest checks covering leakage, targets, CIs, export, and predict
```

---

## 4. Additional Data Sources & Live Prediction

See [`data/README.md`](data/README.md) for the dataset catalogue and reproducible download commands.

The repository includes scripts for:
- NOAA GHCNh station data (the current Model v2 training source).
- Open-Meteo historical ERA5/reanalysis data (separate comparison dataset).
- IEM ASOS/METAR airport observations (separate observation source).

The Predict tab now:
- Defaults historical backtesting to the latest hour that actually exists on the selected date (instead of a hard-coded 18:00).
- Reports a clear validation error if an issue hour is not present in the history.
- Offers an experimental Open-Meteo forecast-model feed for current one-hour inference when internet is available.
- Uses the exported pipelines' training-fitted `SimpleImputer` for intermittent missing numeric weather readings in live inputs. A variable that has no usable reading anywhere in the required seven-hour window is still rejected.

**Important:** The Open-Meteo feed is gridded model data, while the current classifier was trained on NOAA/METAR station observations. Its prediction is a domain-shift experiment, not validated forecast skill. The classifier still predicts only `t+1h`. IEM observations may also be delayed or incomplete; imputation does not make a missing-data live feed equivalent to a complete station observation record.

## 5. Reproducing Pipelines From Scratch

```powershell
.venv\Scripts\python.exe scripts/train_v2_pipeline.py
.venv\Scripts\python.exe scripts/export_models.py
.venv\Scripts\python.exe scripts/refresh_v2_shap_examples.py
.venv\Scripts\python.exe -m pytest tests -v
```

*(Data credit: NOAA NCEI Global Historical Climatology Network hourly — GHCNh, station `INMU0020507`.)*

## Experimental multi-horizon forecasting (new)

A separate experiment can now train independent models for 1-hour, 3-hour and
6-hour thunderstorm-occurrence windows without overwriting the existing Model
v2 artifacts:

```powershell
python scripts/train_multi_horizon.py
```

For a smaller first run, select only one algorithm:

```powershell
python scripts/train_multi_horizon.py --models random_forest
```

The script writes models to `models/multi_horizon/` and evaluation outputs to
`reports/multi_horizon/`. It uses the existing chronological split (2020–2023
train, 2024 validation, 2025–2026 test), selects the F1 threshold on validation
only, and reports hour-level plus event/onset metrics. The persistence baseline
and each ML model are evaluated on the same rows. These are experimental
research outputs; source-coded thunder labels are not independently validated
and results are not operational weather warnings.


---

## 3. Prediction troubleshooting (start here if Predict shows an error)

Run this from the project root after activating the virtual environment:

```powershell
python scripts/check_prediction.py
```

This diagnostic checks whether all four exported pipelines load, whether the bundled
NOAA CSV can be read, and whether a historical t+1h prediction can run. It reports
the precise stage and error if something fails. It does not call the live internet
feed and does not claim to forecast current weather.

### Understand the two prediction modes

- **Historical dataset mode:** chooses an issue hour inside the historical NOAA dataset,
  predicts the next hour, and compares with the next-hour observation if it exists.
  This is a backtest, not a current forecast.
- **Experimental live-input mode:** fetches recent Open-Meteo model-derived weather
  values and uses them as inputs for the classifier. The model was trained on station
  observations, so this source has domain shift and requires independent validation.
- **IEM live-input mode:** uses recent airport METAR/ASOS observations. Intermittently
  missing numeric weather readings can be handled by the imputer fitted on the training
  split, but the mode still fails if thunder-state observations are missing in the required
  seven-hour window or an entire meteorological variable has no usable reading in that window.

If a prediction fails, the dashboard now displays the exception type and message instead
of silently hiding the failure. Do not present a probability as an official weather warning.

### Additional datasets and source documentation

See [`data/README.md`](data/README.md) for verified official source links and download
instructions. Keep NOAA, Open-Meteo, IEM and IMD files separate until source harmonisation
and independent evaluation are complete.


## 4. Multi-horizon experiment status

A Random Forest was trained for 1h, 3h and 6h targets using
`scripts/train_multi_horizon.py --models random_forest`. Results and predictions
are saved under `reports/multi_horizon/`; artifacts are under
`models/multi_horizon/`. In the current run, Random Forest did **not** beat
the persistence baseline on F1 at any horizon. This is a useful research
finding, not a reason to hide the baseline. See
`reports/multi_horizon/experiment_summary.md` before presenting results.

The dashboard's existing Predict panel still runs the original 1-hour exported
Model v2 models. The new 3h/6h artifacts are not yet wired into the UI.
