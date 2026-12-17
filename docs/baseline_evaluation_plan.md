# Baseline evaluation plan (design only)

**No model has been trained and no performance metric exists.** Every table below that holds results is an empty template.
The counts in section 3 are label/data availability counts from the real file (not model output).
The label is still a candidate label (see `label_validation.md`).

## 1. Question and target
For forecast hours `h` in {1, 3, 6}: *will at least one hour with a thunderstorm report (candidate label) occur in the hour buckets `T+1 ... T+h`?*
Targets come from `future/targets.py::make_horizon_target`; NaN targets are excluded (never set to 0).

## 2. Models to compare (same rows, same splits, same metrics)
1. **Always-negative** - only to show why accuracy is misleading (recall is 0 by construction).
2. **Climatology** - probability estimated from *training years only*, by month (or month x hour); threshold chosen on validation.
3. **Persistence** - positive if a thunder report is present in the current hour (and a variant: any report in the last 3 h).
4. **Simple combined baseline** - climatology x persistence (e.g., logistic rule on the two inputs), still no ML library needed.
5. Later ML models (Logistic Regression, Random Forest, SVM, XGBoost) are judged **only by improvement over 2-4** on identical rows.

## 3. Chronological split (never random)
Proposed (matches the README roadmap): **train** 2019 and 2021-2023, **validation** 2024, **test** 2025-01-01 to 2026-10-11 (2020 has only 6 rows and is unusable).
Labelled hours (non-NaN targets) and positive hours, computed from the real file:

| Horizon | Split | Labelled hours | Positive hours | Positive rate |
|---|---|---|---|---|
| 1 h | train / validation / test | 34,575 / 8,717 / 15,019 | 340 / 85 / 215 | 0.98 % / 0.98 % / 1.43 % |
| 3 h | train / validation / test | 34,140 / 8,647 / 14,698 | 638 / 154 / 365 | 1.87 % / 1.78 % / 2.48 % |
| 6 h | train / validation / test | 33,660 / 8,563 / 14,495 | 1,047 / 245 / 565 | 3.11 % / 2.86 % / 3.90 % |

Thunder spells (onsets): train 141, validation 31, test 71. About 82 % of flagged hours fall in the monsoon season, so each period is dominated by a single monsoon; one validation year and one test period give **high-variance** estimates.

Rules:
* Gap/purge: drop rows whose target window crosses a split boundary. Use a gap of at least `h` hours (the existing `chronological_split` default of 6 h equals the largest horizon; a gap of `h + 1` is stricter). Note `chronological_split` splits by **row fractions**, not calendar dates; for the year-based split above, select by date instead.
* Robustness check: **expanding-window folds by year** (e.g., train <=2021 -> validate 2022; train <=2022 -> 2023; ...) and report the spread across folds, not one number.
* The test period is touched **once**, after model/threshold choices are frozen.

## 4. Missing years and temporal gaps
* 2020 is effectively absent; other gaps exist (e.g., 2025-08-30 to 2025-09-02, 86 missing hours). 9,848 of 68,165 grid hours are unobserved (mostly 2020).
* Unobserved target window -> NaN -> excluded. Report, for every split, how many rows were excluded and what share of rows remain.
* Features: build lags on the regular hourly grid (`analysis.hourly_regular`) and call `assert_regular_hourly_index` first (lags are row-based). Lags that reach into a gap are NaN; choose one documented policy (drop rows, or impute using training-only statistics) and apply it identically to all splits. Never bridge the 2020 gap.
* Missing hours may not be random (outages during storms are plausible); check whether missingness correlates with season/hour before trusting results.

## 5. Rare-event handling
Base rates are about 1-4 %, so accuracy is uninformative (always-negative would score about 96-99 %). Use class weights or resampling **inside the training set only**. The no-skill line of a precision-recall curve is the positive rate of that split, so compare average precision against it.

## 6. Metrics (all on the positive class)
* Confusion matrix at the frozen threshold; **precision**, **recall** (probability of detection), **F1**.
* **False alarms**: false positives, false-alarm ratio (= 1 - precision), false alarms per month/season.
* **Missed events**: false negatives, miss rate (= 1 - recall).
* **Precision-recall curve and average precision**; optionally Brier score and a reliability (calibration) plot for probabilistic models.
* **Event-level view** (consecutive positive hours are not independent): a spell counts as detected if an alarm occurs inside the lead window before its onset; count missed spells and false-alarm episodes.
* **Uncertainty**: block bootstrap (by day or by spell/month), not hour-level resampling. With about 71 test spells, intervals will be wide; say so.
* **Threshold** selected on validation only (e.g., best F1, or fixed recall), then frozen.

Results template (to be filled by a script, not by hand):

| Model | Horizon | Precision | Recall | F1 | Average precision | False alarms | Missed events |
|---|---|---|---|---|---|---|---|
| (empty) | | | | | | | |

## 7. Leakage prevention checklist
- [ ] Features at row `T` use only observations up to `T+59 min` (issue time `T+1h`); no later data (tests: `test_leakage.py`).
- [ ] No `thunder_next_*` column in the features (`assert_no_target_leakage`).
- [ ] Lags/trends built on the regular grid; row-based shifts never used on irregular frames.
- [ ] Scalers, imputers, class weights, climatology tables and thresholds are fit on training years only.
- [ ] No random splitting or random cross-validation; any CV is time-ordered.
- [ ] Hyper-parameters are tuned on validation only; the test period is used once.
- [ ] Descriptive findings used to pick features (the notebook's pre-storm profile) were computed on all study years including the test period; recompute on training years before using them to choose features.
- [ ] The label source field (`present_weather`) of hours after `T` is never used as a feature.
- [ ] Software versions, random seeds and data hash are recorded with every reported result.

## 8. Decisions needed from you
1. Confirm the split dates (or an expanding-window design).
2. Decide the persistence rule's hours and whether current-hour thunder is an allowed feature for the ML models.
3. Decide how to treat the P1 codes (recent thunder, lightning-only) before building targets.
