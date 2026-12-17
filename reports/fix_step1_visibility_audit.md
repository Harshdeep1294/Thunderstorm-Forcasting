# Fix Step 1 — Visibility Audit Report

**Date:** 2026-11-28
**Audit script:** `scripts/_visibility_audit.py` (read-only — no existing files modified)
**Purpose:** Explain why the test set effectively ends at 2026-05-27, even though raw station data extends to 2026-10-18.

---

## Executive Summary

The test set ends at **2026-05-27 11:00** (not 2026-10-18) because `visibility_m` becomes massively null from **April 2026 onwards** in the processed dataset. Since every visibility value spawns 7 derived features (original + lag at 1h/3h/6h + change at 1h/3h/6h), a null `visibility_m` causes 7 columns to be null simultaneously. The pipeline's `dropna()` then removes the entire row. The result:

| Month | 2026 Hourly Rows | Surviving after `dropna()` | % surviving |
|---|---|---|---|
| Jan 2026 | 744 | 573 | 77.0 % |
| Feb 2026 | 672 | 432 | 64.3 % |
| Mar 2026 | 744 | 251 | 33.7 % |
| Apr 2026 | 720 | **1** | **0.1 %** |
| May 2026 | 744 | **4** | **0.5 %** |
| Jun–Oct 2026 | 3,346 | **0** | **0.0 %** |

**Root cause confirmed:** `visibility_m` nulls in the processed CSV jump from 0 % (Jan–Feb 2026) to 15 % (Mar), then 67–97 % (Apr–Oct). Every other meteorological variable (temperature, dew point, humidity, pressure) remains fully populated through October 2026.

---

## Section 1 — Monthly Non-Null Counts in Processed Dataset (2024–2026)

The table below shows non-null row counts per month in the processed CSV (`data/processed/ghcnh_psv_2020_2026_hourly.csv`) for key meteorological columns.

**Key observation:** All variables except `visibility_m` have ~100 % data throughout the entire period. `visibility_m` is the only column that collapses.

| Month | Total rows | temp\_c | dew\_pt | humidity | pressure | wind\_spd | wind\_dir | **vis\_m** | present\_weather |
|---|---|---|---|---|---|---|---|---|---|
| 2024-01 | 743 | 743 | 743 | 743 | 743 | 743 | 663 | **743** | 712 |
| 2024-06 | 718 | 718 | 718 | 718 | 718 | 718 | 716 | **718** | 646 |
| 2024-12 | 721 | 721 | 721 | 721 | 721 | 720 | 671 | **719** | 720 |
| 2025-01 | 742 | 742 | 742 | 742 | 742 | 742 | 689 | **742** | 742 |
| 2025-04 | 515 | 515 | 515 | 515 | 515 | 515 | 434 | **515** | 487 |
| 2025-06 | 714 | 714 | 714 | 714 | 714 | 714 | 693 | **714** | 710 |
| 2025-12 | 744 | 744 | 744 | 744 | 744 | 744 | 690 | **744** | 742 |
| **2026-01** | 743 | 743 | 743 | 743 | 743 | 743 | 681 | **743** | 743 |
| **2026-02** | 669 | 669 | 669 | 669 | 669 | 669 | 576 | **669** | 669 |
| **2026-03** | 546 | 643 | 643 | 643 | 643 | 643 | 591 | **546** | 526 |
| **2026-04** | 234 | 716 | 716 | 716 | 716 | 716 | 644 | **234** | 557 |
| **2026-05** | 241 | 744 | 744 | 744 | 744 | 741 | 719 | **241** | 723 |
| **2026-06** | 234 | 685 | 685 | 685 | 685 | 685 | 638 | **234** | 538 |
| **2026-07** | 159 | 743 | 743 | 743 | 743 | 743 | 659 | **159** | 743 |
| **2026-08** | 96 | 744 | 744 | 744 | 744 | 744 | 605 | **96** | 741 |
| **2026-09** | 157 | 720 | 720 | 720 | 720 | 720 | 616 | **157** | 720 |
| **2026-10** | 12 | 418 | 418 | 418 | 418 | 418 | 294 | **12** | 418 |

> Bold rows in 2026 show the collapse of `visibility_m` while all other variables remain intact.

**Monthly `visibility_m` null rate in 2026 (processed data):**

| Month | Total obs | Non-null vis\_m | Null vis\_m | % null |
|---|---|---|---|---|
| 2026-01 | 743 | 743 | 0 | **0.0 %** |
| 2026-02 | 669 | 669 | 0 | **0.0 %** |
| 2026-03 | 546 | 546 | 97 | **15.1 %** |
| 2026-04 | 234 | 234 | 482 | **67.3 %** |
| 2026-05 | 241 | 241 | 503 | **67.6 %** |
| 2026-06 | 234 | 234 | 451 | **65.8 %** |
| 2026-07 | 159 | 159 | 584 | **78.6 %** |
| 2026-08 | 96 | 96 | 648 | **87.1 %** |
| 2026-09 | 157 | 157 | 563 | **78.2 %** |
| 2026-10 | 12 | 12 | 406 | **97.1 %** |

The sharp transition happens between February and March 2026, suggesting a **station reporting change around March 2026** — not random sensor noise.

---

## Section 2 — Why `visibility_m` Is Missing and What It Means for SHAP

### What the data shows

- **Jan–Feb 2026:** `visibility_m` is 100 % populated. Values are plausible METAR-style integers (1500, 2000, 4000 m etc.).
- **Mar–Oct 2026:** `visibility_m` drops to 15–97 % null. All other variables (temperature, dew point, humidity, pressure, wind speed) remain fully populated throughout.
- The raw CSV (`data/raw/ahmedabad_vaah_ghcnh_hourly.csv`) already has this pattern — it is **not introduced by the preprocessing pipeline**. The NOAA GHCNh source data for INMU0020507 stopped reporting visibility from approximately March 2026 onwards.

### Most likely causes (in order of probability)

1. **METAR station reporting change:** Starting around March 2026, the VAAH METAR may have switched to CAVOK (Ceiling And Visibility OK — a combined token meaning >10 km visibility and no significant cloud) or begun omitting the explicit VVVV group when conditions were unremarkable. CAVOK does not produce a numeric visibility value in GHCNh parsing; it is typically left null.

2. **GHCNh data feed truncation:** The NOAA GHCNh hourly feed for INMU0020507 may have stopped ingesting the VVVV visibility token after a reporting format change, even though other elements continue to be recorded.

3. **Sensor or observer practice change:** Less likely given that all other variables continue normally.

### Impact on `visibility_m` as the top SHAP feature

`visibility_m` is the **#1 SHAP feature for Random Forest** and **#2 for XGBoost** precisely because it was always present during the training years (2020–2023) and strongly co-varies with storm approach. However:

- Because `visibility_m` is **null for 67–97 % of Apr–Oct 2026 rows**, those rows are simply excluded from the model's test set by `dropna()`.
- The model never sees these rows at all — it does not predict on them, and they do not appear in test metrics.
- The 1,261 rows that survive in 2026 (Jan–May) happen to be the minority of hours where visibility was still reported. This is a **biased surviving sample** — it over-represents hours with explicit visibility readings (often low visibility / adverse weather conditions) and under-represents clear daytime hours where CAVOK would have been used.
- **This means the test set covering 2026 is both tiny and unrepresentative.** The 91 test-set positives all fall in 2025; the 2026 "portion" effectively has 0 usable monsoon months.

### What `visibility_m` values look like when present in 2026

The non-null values in 2026 are all plausible METAR visibility integers:
2000 m (1,153 rows), 4000 m (1,032), 3000 m (358), 2500 m (163), 5000 m (110), etc.
There are **no obviously wrong values** (no −9999 sentinel, no 999999 flags). The issue is absence, not encoding corruption.

---

## Section 3 — Exact Split Boundaries and Positive Counts

The pipeline uses **calendar-year splits** (train 2020–2023 / val 2024 / test 2025–2026), applied to the data **after `dropna()`**.

### After `dropna()` — what actually goes into the model:

| Split | Start timestamp | End timestamp | Rows | Storm positives |
|---|---|---|---|---|
| **Train** | 2020-01-01 | 2023-12-31 | 26,855 | 324 |
| **Validation** | 2024-01-01 | 2024-12-31 | 6,964 | 76 |
| **Test** | 2025-01-01 | **2026-05-27 11:00** | 7,595 | 91 |

### Test set breakdown by year (after `dropna()`):

| Year | Rows | Storm positives |
|---|---|---|
| 2025 | 6,334 | **91** |
| 2026 | 1,261 | **0** |

### Test set breakdown by month:

| Month | Rows after dropna | Storm positives |
|---|---|---|
| 2025-01 | 593 | 0 |
| 2025-02 | 445 | 0 |
| 2025-03 | 417 | 0 |
| 2025-04 | 281 | 0 |
| 2025-05 | 667 | **29** |
| 2025-06 | 624 | **26** |
| 2025-07 | 649 | 9 |
| 2025-08 | 565 | 14 |
| 2025-09 | 466 | 11 |
| 2025-10 | 525 | 2 |
| 2025-11 | 491 | 0 |
| 2025-12 | 611 | 0 |
| 2026-01 | 573 | 0 |
| 2026-02 | 432 | 0 |
| 2026-03 | 251 | 0 |
| 2026-04 | **1** | 0 |
| 2026-05 | **4** | 0 |
| 2026-06–10 | **0** | 0 |

### In the raw hourly grid (before `dropna()`), 2026 has:

| Month | Grid rows | vis\_m null | vis\_m lag/chg nulls | Rows killed by dropna |
|---|---|---|---|---|
| 2026-01 | 744 | 1 (0.1 %) | ~4 | 171 |
| 2026-02 | 672 | 3 (0.4 %) | ~11 | 240 |
| 2026-03 | 744 | 198 (27 %) | ~263 | 493 |
| 2026-04 | 720 | 486 (68 %) | **719** | 719 |
| 2026-05 | 744 | 503 (68 %) | **740** | 740 |
| 2026-06–10 | 3,346 | 2,257 (67–97 %) | **all** | **all** |

---

## Section 4 — Which Feature Column Specifically Causes Row Removal?

In the full 2026 feature matrix (6,970 rows, before `dropna()`), columns with null values are:

| Column | Null count | % null |
|---|---|---|
| `visibility_m_chg1h` | 5,043 | **72.4 %** |
| `visibility_m_chg6h` | 4,040 | **58.0 %** |
| `visibility_m_chg3h` | 4,021 | **57.7 %** |
| `visibility_m` | 3,879 | **55.7 %** |
| `visibility_m_lag1h` | 3,878 | **55.6 %** |
| `visibility_m_lag3h` | 3,877 | **55.6 %** |
| `visibility_m_lag6h` | 3,874 | **55.6 %** |
| `wind_direction_deg` | 455 | 6.5 % |
| *(other wind direction lags)* | 455–787 | 6.5–11.3 % |
| *(all other variables)* | 145–234 | 2.1–3.4 % |

> `visibility_m` and its 6 derived columns account for virtually all row loss in 2026.
> All other columns have manageable null rates (2–11 %).

---

## Conclusions and Options Going Forward

### What is confirmed (read-only audit)
1. `visibility_m` goes null for 67–97 % of April–October 2026 hours in the NOAA GHCNh processed data. This is not random; it starts sharply in March 2026 — consistent with a METAR reporting change (likely CAVOK adoption or a feed-level change at the source).
2. The `dropna()` call in the pipeline removes all rows where any feature is null, which eliminates essentially all 2026 data beyond May.
3. All 91 test-set positives fall in 2025. The 2026 portion contributes only 1,261 rows with 0 storm hours — none of the monsoon months (Jun–Sep) are represented.
4. All other meteorological variables (temperature, dew point, humidity, pressure) are fully populated through October 2026.

### Three possible fixes (not yet implemented — awaiting your decision)

**Option A — Drop `visibility_m` from features entirely**
- Pros: simple; retains all 2026 rows; model still trains on 6 strong base variables + temporal features.
- Cons: loses the top SHAP feature for RF/XGBoost (mean |SHAP| 0.015 / 0.399); will likely reduce RF precision.
- Impact on feature count: 53 → 46 (lose visibility base + 6 lag/change columns).

**Option B — Impute missing `visibility_m` with training-mean (or monthly-mean) instead of `dropna()`**
- Pros: retains all 2026 rows; `visibility_m` stays a feature; no retraining with fewer features.
- Cons: mean-imputed visibility carries no real meteorological signal for those hours; SHAP values for `visibility_m` will be artificially suppressed for 2026 predictions; must be careful that the imputer is fitted on training data only.
- Recommended only if you need a quick fix and understand that visibility is unreliable for 2026.

**Option C — Make `visibility_m` optional: use it when available, exclude it otherwise**
- Requires two separate model variants (with/without visibility) or a strategy like `IterativeImputer` with other predictors.
- Most complex but most rigorous.

**Recommended action:** If the goal is to test on a full 2026 monsoon season, **Option A** (drop visibility from features) is the cleanest and most defensible for a research paper. The other 6 meteorological variables plus 46 lag/change/cyclical features still provide substantial information.

---

## Source Files (All Read-Only)

| File | Role |
|---|---|
| `data/processed/ghcnh_psv_2020_2026_hourly.csv` | Processed dataset (not modified) |
| `data/raw/ahmedabad_vaah_ghcnh_hourly.csv` | Raw CSV (not modified) |
| `reports/model_comparison_metrics.json` | Existing trained metrics (not modified) |
| `reports/baseline_lr_metrics.json` | Original baseline (not modified) |
| `scripts/_visibility_audit.py` | Audit script (new, read-only) |
