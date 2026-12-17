# Project review and improvement plan

## Changes applied in this revision

1. **Historical prediction hour selection fixed.** The Predict tab now offers only hours that exist on the selected date and defaults to the latest available observation. The bundled dataset ends at 09:00 IST on its final date, so the former hard-coded 18:00 default selected a non-existent issue hour.
2. **Clear missing-issue-hour validation.** The inference pipeline now raises an actionable `PredictionInputError` when the selected issue hour is not present in the supplied history.
3. **Additional input dataset route.** Added an optional Open-Meteo forecast-model input path to the Predict tab, with explicit domain-shift warnings. This gives the dashboard a current-data route when internet access is available.
4. **Dataset documentation.** Added `data/README.md` documenting the bundled NOAA files and commands for downloading Open-Meteo historical data and IEM METAR observations.

## Further improvements recommended

### High priority
- Independently validate the thunderstorm target against IMD records, lightning observations, or another trusted event source. METAR/WMO thunder codes are currently candidate labels.
- Evaluate the Open-Meteo and IEM sources separately before combining or retraining. They have different observation processes, spatial resolution, and missingness.
- Add 3-hour and 6-hour targets only after building chronological splits and re-running leakage checks from scratch.
- Report event-level recall, false-alarm episodes, onset hit rate, PR-AUC, and confidence intervals; do not rely on accuracy alone.
- Add a clear “data is stale” indicator and show the latest input timestamp in every live prediction result.

### Medium priority
- Add station/source-aware validation (train on one source, test on another) to measure generalisation.
- Compare the ML models with persistence and seasonal/climatology baselines.
- Add calibration plots and Brier score so probabilities can be interpreted more carefully.
- Add a model/data manifest recording training date, source file hash, package versions, feature list, and validation thresholds.
- Add automated checks for timestamp timezone, duplicate rows, gaps, out-of-range values, and missing required fields for every downloaded dataset.

### Research limitations to state in the report
- The current deployed classifier predicts only t+1 hour, not a full-day or multi-day thunderstorm forecast.
- Historical dataset mode is a backtest/simulation, not a live forecast.
- The Open-Meteo live input is a model-grid feed while training used NOAA/METAR station data; its predictions are experimental until independently evaluated.
- This system is a research prototype and must not be used for aviation or public safety decisions.

## Reproducibility note
The exported joblib models were created with scikit-learn 1.9.1. Use the exact versions pinned in `requirements.txt` when loading the artifacts; loading under a different scikit-learn version can produce compatibility warnings or unexpected behaviour.
