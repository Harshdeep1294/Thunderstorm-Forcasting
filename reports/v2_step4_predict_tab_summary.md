# Model v2 Dashboard Predict Tab Summary (`app/streamlit_app.py`)

**Date:** 2026-12-07
**Dashboard:** `app/streamlit_app.py` (new 11th tab `"🔮 Predict"`)
**Helpers:** `app/predict_helpers.py`
**Tests:** `tests/test_streamlit_predict_tab.py` (`7` new tests)
**Protected files untouched:** `data/raw/`, `reports/baseline_lr_metrics.json`, `reports/baseline_lr_predictions.csv` (`20-10-2026 06:55 PM`)

> [!IMPORTANT]
> **Research Prototype Disclaimer:** The `"🔮 Predict"` tab runs pre-fitted exported Model v2
> pipelines on historical/supplied hourly windows for station **INMU0020507 (Ahmedabad Airport,
> VAAH)**. Predictions estimate 1-hour-ahead (`t + 1 h`) thunderstorm probability using METAR
> `TS*` labels not yet independently validated against IMD or lightning records. **NOT for
> aviation, weather warning, or safety-critical decisions.**

---

## 1. What Was Built in `app/streamlit_app.py` & `app/predict_helpers.py`

Preserved all `10` existing exploration, model comparison, threshold tuning, SHAP, label-readiness, and quality-report tabs intact, and added `"🔮 Predict"` (`tabs[10]`):

### Zero-Retraining Architecture & Safety Banner
- Uses `@st.cache_resource` around `load_all_exported_models(models_dir=ROOT / "models")` — **never retrains models on dashboard launch**.
- Displays a prominent red safety banner inside the Predict tab explicitly warning that outputs are an M.Tech research prototype (`1 h` ahead `t + 1 h`) and NOT for aviation, weather warning, or safety-critical use.

### Four Supported Input Modes
1. **Search a past hour (dataset):** Pick any IST date and hour (`0–23`) from the loaded dataset; slices the lookback window (`<= issue_time`, `192` h) via `build_dataset_history_window`, runs `predict_next_hour`, and displays actual observed `t + 1 h` METAR ground truth afterward for honest post-hoc verification.
2. **Manual entry form:** Enter IST date/hour, current/recent thunder state (`thunder_now`, `thunder_lag1h`, `thunder_lag3h`, `hours_since_last_thunder`), and surface readings at `Now (0 h)`, `1 h ago`, `3 h ago`, and `6 h ago`. `build_manual_history_df` leaves unentered intermediate hours (`2 h, 4 h, 5 h ago`) as `NaN` rather than fabricating them as observed (`require_contiguous_7h_thunder=False`).
3. **CSV upload (`>= 7` hourly rows):** Downloadable 7-row sample template CSV (`sample_prediction_template_csv`) plus CSV uploader parsed via `load_weather_csv` and validated via `predict_next_hour`.
4. **Optional live fetch (IEM ASOS/METAR):** Uses `fetch_live_iem_window` (`parse_iem_asos_response`) matching `scripts/download_iem_metar.py` to fetch recent VAAH observations (IST), wrapped cleanly in `try / except` so offline or failed network calls display a clear warning without crashing.

### Structured Forecast & SHAP Output (`_render_prediction_results`)
- Shows **Forecast Issue Time (IST)**, **Target Hour (IST — next 1 h)**, and **1-hour Persistence Baseline (`thunder[t]`)** side by side.
- Shows per-model probability gauges (`st.progress`), plain-language alert bands (`Elevated`, `Watch / Screening`, `Low` via `plain_language_alert_level`), and `"yes"` / `"no"` alerts at all three 2024 validation thresholds (`max_f1`, `recall_ge70`, `precision_ge50`).
- Displays a per-model interactive horizontal SHAP bar chart (`green` = pushes toward storm risk, `red` = pushes away) and driver table.

---

## 2. Pytest Results (Observed)

```
.venv\Scripts\python.exe -m pytest tests -v --tb=short
============================= test session starts =============================
platform win32 -- Python 3.14.3, pytest-9.1.1, pluggy-1.7.0 -- D:\thunderstorm_project\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: D:\thunderstorm_project
plugins: anyio-4.15.1
collecting ... collected 168 items
...
============================= 168 passed in 12.27s =============================
```

- `161` prior tests + **`7` new tests** in `tests/test_streamlit_predict_tab.py` covering AST syntax & no-retrain check, template CSV end-to-end prediction, manual anchor `NaN` preservation, dataset lookback + ground-truth extraction, IEM parser + offline `RuntimeError` handling, and plain-language alert band formatting.

---

## 3. Run Locally

```powershell
cd D:\thunderstorm_project
.venv\Scripts\streamlit.exe run app/streamlit_app.py
```
