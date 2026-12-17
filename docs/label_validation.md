# Thunderstorm label validation (Stage 2 review)

**Status: the label is a CANDIDATE label. It has not been validated against any independent source.**
This document describes what the existing code does and what is still unproven. **No label logic was changed in Stage 2.**
All counts below were recomputed from `data/raw/ahmedabad_vaah_ghcnh_hourly.csv` for the study period
(2019-01-01 to 2026-10-11, 58,317 hourly rows) unless stated otherwise.

## 1. Source fields

| Stage | Field(s) | Where |
|---|---|---|
| Raw NOAA GHCNh `.psv` | `DATE` (UTC), `pres_wx_MW1-3` (manual present weather), `pres_wx_AW1-3` (automated present weather), `REM` (METAR remarks/report text) | read in `src/thunderstorm/ghcnh.py` (`USECOLS`, `WX_COLS`) |
| Hourly CSV | `timestamp` (IST, start of the hour), `present_weather` (space-separated tokens, e.g. `HZ:05 TS:95`), `obs_count` (number of raw observations merged into that hour) | produced by `ghcnh.to_hourly` |
| Flag | `analysis.thunder_candidate_flag(df)` | reads `present_weather` (and `weather_code` if such a column exists) |

Notes:
* `pres_wx_AU1-3` is **not** read.
* The CSV has **no numeric `weather_code` column**, so the Open-Meteo style branch (`THUNDER_WMO_CODES = {95, 96, 99}`) is dormant for this dataset (see problem P4).
* Observations are bucketed by `floor(IST time, 1 h)`. The row stamped `T` therefore summarises observations from `[T, T+1h)`.

## 2. Official code definitions relied on

Two code families appear in the data. **The `TS:` prefix is added by NOAA's formatting; the number is the underlying code.**

**(a) WMO Code Table 4677 (`ww`, manual stations; the NOAA "MW" fields).** Definitions as published in a public copy of the table
(https://trac.lmd.jussieu.fr/LMDZ_WRF/export/2013/lmdz_wrf/trunk/tools/wmo_4677.code, a copy of the BADC/CEDA table; **I could not open the WMO Manual on Codes itself**):

| Code | Meaning | Present in data as | In current flag? |
|---|---|---|---|
| 13 | Lightning visible, no thunder heard | bare `13` (37 study hours; 26 not otherwise flagged) | No |
| 17 | Thunderstorm, no precipitation at the time of observation | `TS:17` (194 h) | Yes |
| 29 | Thunderstorm (with/without precipitation) during the **preceding hour, not at observation time** | `TS:29` (1 h) and bare `29` (16 h) | `TS:29` yes, bare `29` **no** |
| 91-94 | Rain/snow/hail at observation time; thunderstorm during the **preceding hour, not at observation time** | bare `93` (1 h, full history) | No |
| 95 | Thunderstorm, slight/moderate, no hail, with rain/snow at observation time | `TS:95` (458 h) | Yes |
| 96 | Thunderstorm, slight/moderate, with hail | `TS:96` (5 h) | Yes |
| 97 | Thunderstorm, heavy, no hail, with rain/snow | `TS:97` (56 h) | Yes |
| 98 / 99 | Thunderstorm with dust/sandstorm / heavy with hail | not seen in this data | `TS:`-prefixed would be flagged |
| 89-90 | Hail shower(s) **not associated with thunder** | (see `TS:90` below) | n/a |

**(b) NOAA's automated/METAR-derived table (the NOAA "AW" fields).** NCEI's sister product documentation (Local Climatological Data,
https://www.ncei.noaa.gov/pub/data/cdo/documentation/LCD_documentation.pdf) lists:
`TS:90` Thunderstorm; `TS:91` slight/moderate, no precipitation; `TS:92` slight/moderate, with rain and/or snow showers; `TS HAIL:93`; `TS:94` heavy, no precipitation; `TS:95` heavy, with rain showers and/or snow; `TS+HAIL:96`; `+FC:99` tornado.
**I could not open the GHCNh documentation PDF itself** (`https://www.ncei.noaa.gov/oa/global-historical-climatology-network/hourly/doc/ghcnh_DOCUMENTATION.pdf`, Table 5a-c); a search snippet showed it uses the same `TS:90`/`TS:91` wording. Please confirm the exact tables there.

**(c) METAR text:** `TS` = thunderstorm; `VC` prefix = in the vicinity (not at the aerodrome); `TEMPO`/`BECMG`/`PROB` groups are forecasts, not observations.

## 3. How observed thunderstorm reports are identified (current logic, unchanged)

1. `ghcnh._obs_wx` builds, for every raw observation, the set of non-empty tokens from the six `MW`/`AW` columns **verbatim**.
2. If the observation's METAR text (cut off at the first `TEMPO/BECMG/NOSIG/FM/PROB` group) contains a `TS` group and no token already starts with `TS`, the token `TS(METAR)` is added. (Regex also accepts `VC`, `RE`, `SH` prefixes.)
3. Observations are merged per IST hour: the **set union** of tokens.
4. `thunder_candidate_flag` is `True` when `present_weather` (upper-cased) matches `(?:^|[\s,;])(?:[-+]|VC)?TS`, i.e. **any token starting with `TS`** (`TS:95`, `TS(METAR)`, `VCTS`, `TSRA`, ...).
5. Result: **640 flagged hours (1.10 %)** and **243 separate spells** (>= 3 quiet hours between spells) in the study period. Study-period tokens: `TS:95` 458, `TS:17` 194, `TS:92` 98, `TS:97` 56, `TS:90` 18, `TS(METAR)` 6, `TS:96` 5, `TS:29` 1 (an hour can carry several tokens). The 6 `TS(METAR)` hours all coincide with another `TS:` token, so they add no extra hours.
6. Rain is never treated as thunder.

## 4. Candidate, negative and unknown labels

| Class | Definition in the code | Study-period size |
|---|---|---|
| Candidate positive | hour exists in the file **and** flag is `True` (`hourly_regular()["thunder"] == 1`) | 640 h |
| Candidate negative | hour exists in the file and flag is `False` (includes hours whose `present_weather` is blank) | remainder of observed hours; 4,625 observed hours (7.93 %) have blank `present_weather` |
| Unknown | hour has **no row at all** -> `NaN` on the regular grid (`asfreq("h")`) | 9,848 hours on the 2019-2026 grid, almost all in 2020 |

Important: a blank `present_weather` is counted as "no thunder"; the data cannot distinguish "nothing to report" from "not reported" (also stated in `reports/data_quality_report.md`).

## 5. How forecast targets are aligned with future times

`future/targets.py::make_horizon_target(event, h)`: for the row stamped `T`, the target is **1** if any flagged hour exists among `T+1 ... T+h`; **0** only if all `h` hours are observed and none is flagged; otherwise **NaN** (some hour unobserved, or the window runs past the end of the data). Rows with NaN targets must be dropped from training and evaluation, never filled with 0. (Behaviour covered by `tests/test_missing_targets.py`.)

Timing convention to adopt explicitly: because row `T` contains observations up to `T+59 min`, **features in row `T` are only available at issue time `T+1h`**, and the target window `T+1 ... T+h` (hour buckets) starts exactly at that moment. The convention is consistent, but the effective lead time is "reports in the hour buckets starting at issue time", not "starting at `T`". State this in any write-up.

## 6. Substantive problems found (NOT fixed - proposals only)

| # | Problem | Size in study period | Proposed correction (needs your decision) |
|---|---|---|---|
| P1 | "Thunderstorm during the preceding hour" codes (`29`, `91`-`94`) and "lightning, no thunder" (`13`) are handled inconsistently: `TS:29` is flagged but bare `29`/`9x` are not | 16 h carry bare `29`/`91-94` tokens (11 not otherwise flagged); 37 h carry `13` (26 not otherwise flagged) | Keep the main target as "thunder at observation time"; build separate columns `thunder_recent` (29, 91-94) and `lightning_only` (13); report a sensitivity analysis. |
| P2 | The origin column (`MW` vs `AW`) is lost when tokens are merged. The same `TS:xx` number means different things in the two tables (e.g. `TS:92`, `TS:90`) | `TS:92` 98 h, `TS:90` 18 h = 104 distinct hours (16.2 % of flagged hours). **All 104 also carry another `TS:` token** (checked), so the 640-hour count would not change if these two tokens were reinterpreted; the origin is still unverified | Re-read the raw `.psv` files, keep separate `present_weather_MW` / `_AW` strings, and confirm what these two codes mean in this station's records. Lower priority than P1 because the current count does not depend on them. |
| P3 | Blank `present_weather` = "no thunder" is an assumption | 4,625 h | Compare with `REM` text for a sample; consider an "unknown" class for hours whose raw record has no weather fields at all. |
| P4 | `THUNDER_WMO_CODES = {95, 96, 99}` follows Open-Meteo's reduced table. For WMO 4677 data it would miss 17, 97, 98 | 0 h (no numeric column here) | Do not reuse it for GHCNh-type data; revisit only if a numeric code source is added. |
| P5 | Hour stamp = start of the bucket (section 5) | all rows | Document (done here); consider stamping buckets by their end time before the modelling stage. |
| P6 | `VC` (vicinity) reports could be included through `TS(METAR)` | 0 extra hours | Decide whether vicinity counts as a positive. |
| P7 | Two stray tokens (`41.0`, `NONE:03`) show codes parsed as numbers/text | 2 tokens | Clean in `ghcnh.py` when the raw files are re-processed. |

## 7. Evidence still needed before the label can be called validated

1. Raw-file audit: split `MW` vs `AW` tokens; list every distinct `TS*` token with its column of origin (resolves P2).
2. Manual review of a random sample of flagged hours and of non-flagged hours **in the monsoon season** against the raw METAR text (estimates false positives and false negatives of the flag).
3. Independent evidence for sample dates: IMD station/daily weather records for Ahmedabad and an independent lightning-detection source (e.g., a lightning location network or satellite lightning product covering the area). Report agreement counts, not just anecdotes.
4. Check observation practice: how many hours per day are actually observed (the file has 99.05 % of consecutive steps equal to 1 h but a whole missing year), whether night-time reporting differs, and whether thunder is reported more or less often at certain hours.
5. Decide and write down what "thunderstorm occurrence" means for the research question (airport METAR report vs thunder anywhere in the city) because the single-station label only answers the first.
6. Re-run label counts after any change (the label-readiness table in the notebook/dashboard) and record the old vs new counts.
