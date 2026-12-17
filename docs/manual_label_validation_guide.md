# Manual Label-Validation Guide (METAR vs. IMD / Lightning)

**Purpose:** Support an honest, reproducible spot-check of the METAR-derived thunderstorm target (`thunder_next_1h`) at Ahmedabad Airport (VAAH / INMU0020507) against independent meteorological sources (IMD daily/synoptic bulletins, IMD radar summaries, or ISRO/IMD lightning archives).

> [!IMPORTANT]
> Automated code in this repository **does not** contain or fabricate external IMD or lightning
> observations. All external verification columns in the generated CSV are intentionally blank for
> manual completion by the researcher.

---

## 1. Generate the Spot-Check Sample

Run from the project root:

```powershell
.venv\Scripts\python.exe scripts/sample_events_for_spot_check.py
```

This deterministically (`random_state=42`) samples up to **40 held-out test timestamps** into `reports/label_validation_spot_check_sample.csv` across four categories (`10` rows each when available):

| Category | Meaning | Why inspect it? |
|---|---|---|
| `confirmed_ts_rf_hit` | `y_true_metar_ts=1`, `rf_y_pred=1` | Confirm RF hits align with real storms in external records |
| `confirmed_ts_rf_miss` | `y_true_metar_ts=1`, `rf_y_pred=0` | Check whether missed `TS*` hours were true storms or minor/vicinity (`VCTS`) reports |
| `false_alarm_no_ts` | `y_true_metar_ts=0`, `rf_y_pred=1` | Check whether RF false alarms coincided with uncoded storms, squalls (`SQ`), or heavy rain (`RA`) |
| `rain_without_ts_negative` | `y_true_metar_ts=0`, `rf_y_pred=0`, `RA/SHRA` in `target_present_weather` | Verify whether rain-without-`TS` hours really lacked lightning/thunder in IMD records |

---

## 2. Columns in the Generated CSV

- **Timestamp note:** `origin_timestamp_ist` (`t`) is when the forecast is issued; **`target_timestamp_ist` (`t + 1 h`)** is the hour you check in external IMD or lightning records. Both timestamps are **IST (UTC +05:30)**, matching the processed GHCNh dataset.
- **`target_present_weather`**: Raw METAR present-weather string(s) at `target_timestamp_ist` (for example `TS:95`, `TSRA`, `VCTS`, `RA:61`, `HZ:05`, or blank).
- **Blank columns to fill manually:**
  - `imd_bulletin_match`: `YES` / `NO` / `UNAVAILABLE` (from IMD Regional Meteorological Centre Ahmedabad synoptic/METAR logs)
  - `lightning_network_match`: `YES` / `NO` / `UNAVAILABLE` (within ±15–30 km of VAAH and ±30 min of `target_timestamp_ist`)
  - `reviewer_verdict`: `CONFIRMED_TS`, `NON_TS_CONFIRMED`, `AMBIGUOUS_VCTS`, or `MISSING_EXT`
  - `notes`: free-text observation (e.g. "VCTS reported in METAR; lightning stroke 12 km NE at 17:45 IST")

---

## 3. Recommended Verification Protocol for the M.Tech Thesis

1. **Check `VCTS` vs. overhead `TS`:** Notice how many `confirmed_ts_rf_miss` or `confirmed_ts_rf_hit` rows carry `VCTS` (thunderstorm in vicinity, 8–16 km) rather than overhead `TS`/`TSRA`.
2. **Check `false_alarm_no_ts`:** If RF flagged `t+1h` during `RA` or `SQ` (squall) without `TS*`, external lightning records tell you whether METAR simply missed thunder or it truly was non-thundery rain.
3. **Report honest agreement rates:** Once filled, report simple sample statistics in Chapter 2/4 (e.g., *"Out of N sampled METAR TS* hours cross-checked against external source X, K matched (P%), M had missing external logs"*). Never backfill missing external rows as agreement.
