# Dataset catalogue — Ahmedabad Thunderstorm Forecasting

## Bundled datasets

| File | Source | Role | Notes |
|---|---|---|---|
| `raw/GHCNh_INMU0020507_2020.psv` … `2026.psv` | NOAA NCEI GHCNh | Original station observations | Annual source files for station `INMU0020507` / VAAH. |
| `raw/ahmedabad_vaah_ghcnh_hourly.csv` | NOAA NCEI GHCNh | Earlier hourly export | Preserved raw-derived export. |
| `processed/ghcnh_psv_2020_2026_hourly.csv` | NOAA NCEI GHCNh | Active model dataset | The four exported Model v2 pipelines were trained against this dataset. |

The processed dataset currently contains 58,618 hourly rows and spans 2020-01-01 05:00 to 2026-10-18 09:00 (IST). The model's positive label is derived from reported thunder codes; it is a candidate label, not independently verified ground truth.

## Additional datasets you can add

The repository already includes download scripts for two complementary sources:

### 1. Open-Meteo historical archive (reanalysis)
```powershell
python scripts/download_open_meteo.py --start 2019-01-01 --end 2026-10-18
```
Default output: `data/raw/ahmedabad_open_meteo.csv`.

This is gridded ERA5/reanalysis data, not a station observation. It is useful for comparison, broader weather-variable coverage, and sensitivity experiments. Its WMO thunderstorm codes are model-derived candidate labels.

### 2. IEM ASOS/METAR airport observations
```powershell
python scripts/download_iem_metar.py --station VAAH --start 2019-01-01 --end 2026-12-11
```
Default output: `data/raw/ahmedabad_iem_metar_hourly.csv`.

This source aggregates airport METAR/ASOS observations to hourly values. Availability and variable completeness for VAAH must be checked after download.

Both CSVs are automatically listed in the Streamlit sidebar after they are saved in `data/raw/`.

## Important data-handling rules

1. Do not concatenate NOAA station observations, Open-Meteo reanalysis, and IEM METAR into one training table without source harmonisation and a source-aware evaluation.
2. Keep the NOAA-trained model evaluation unchanged as the baseline. Train and evaluate a separate experiment when adding a new source.
3. Keep timestamps in `Asia/Kolkata` consistently. Confirm the provider timezone before comparing records.
4. Compare variable units and missingness before training (°C, hPa, km/h, degrees, mm, metres).
5. Record provider, station/grid location, download date, date range, licence/attribution, and any resampling in a dataset manifest.
6. Open-Meteo historical archive requires attribution: “Weather data by Open-Meteo.com” (CC BY 4.0). Check current provider terms before redistribution or publication.

## Experimental live input

The Predict tab now includes an optional Open-Meteo forecast-model input. It retrieves recent completed hourly values and runs the existing one-hour classifier. This is a domain-shift experiment because the model was trained on NOAA/METAR station observations; do not report its output as validated forecast skill.

## Multi-horizon experiments

The NOAA GHCNh dataset remains the reference training source. Run
`python scripts/train_multi_horizon.py` to create separate 1 h, 3 h and 6 h
forecast-window experiments. The script does not concatenate Open-Meteo or IEM
data into the NOAA table. Each external source should first be downloaded,
audited for timestamp/units/missingness, and evaluated as a separate dataset.


## Official dataset download links (checked December 2026)

Use these sources as separate datasets first. Do not merge them directly into the NOAA training table.

| Dataset | Download / documentation | Best use in this project |
|---|---|---|
| NOAA GHCNh | https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly | Primary station-observation dataset. Search for station `INMU0020507`; bulk PSV/Parquet downloads are available. |
| Open-Meteo Historical Weather (ERA5 / ERA5-Land) | https://open-meteo.com/en/docs/historical-weather-api | Additional gridded historical weather variables for comparison and sensitivity experiments. Not a station observation. |
| Open-Meteo Historical Forecast | https://open-meteo.com/en/docs/historical-forecast-api | Archived model forecasts, useful for evaluating forecasts as issued rather than using reanalysis. |
| IEM ASOS/METAR — India network | https://mesonet.agron.iastate.edu/request/download.phtml?network=IN_ASOS | Airport weather reports including METAR observations. Search/select VAAH where available; completeness varies. |
| IEM ASOS API documentation | https://mesonet.agron.iastate.edu/api/ | API reference for scripted airport-observation downloads. |
| India Meteorological Department Data Service Portal | https://dsp.imdpune.gov.in/ | Official route to request Indian station observations, satellite and other meteorological data. Registration, availability checks and possible charges apply. |
| NASA GPM IMERG | https://gpm.nasa.gov/data/imerg | Satellite precipitation estimates for rainfall context. This is NOT a direct lightning or thunderstorm ground-truth dataset. |

### Recommended download order

1. Keep the bundled NOAA GHCNh dataset as the reproducible baseline.
2. Download Open-Meteo ERA5 historical data for the Ahmedabad coordinates using the existing project script:
   ```powershell
   python scripts/download_open_meteo.py --start 2020-01-01 --end 2026-10-18
   ```
3. Download IEM airport reports, if VAAH is available:
   ```powershell
   python scripts/download_iem_metar.py --station VAAH --start 2020-01-01 --end 2026-12-11
   ```
4. Check each downloaded file's row count, timestamp timezone, missingness, units and weather-code coverage before analysis.
5. Keep each source in its own file and report source-specific performance. Only build a harmonised dataset after matching station/grid location, timestamps, variables and label definitions.

### Important label-validation note

Open-Meteo WMO weather codes and METAR `TS*` codes are useful candidate event indicators, but they are not automatically interchangeable. IMERG measures precipitation, not lightning. For a stronger thunderstorm-onset validation study, request suitable IMD lightning/radar/station observations or another documented lightning observation product, and record its spatial and temporal resolution.
