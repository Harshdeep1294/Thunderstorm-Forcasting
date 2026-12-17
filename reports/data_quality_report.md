# Data Quality Report

**Data source label:** NOAA NCEI GHCNh station INMU0020507 (AHMEDBABAD INDIA), hourly aggregate of METAR obs, times in IST

## 1. Coverage
- Rows: 58,317
- Columns: 13
- Start: 2019-01-01 05:00:00
- End: 2026-10-11 09:00:00
- Span: 2840.2 days
- Years present: [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
- Rows dropped for unreadable timestamp: 0

## 2. Duplicates
- Duplicate timestamps: 0
- Fully duplicated rows: 0

## 3. Timestamp intervals
- Most common step: 0 days 01:00:00
- % of steps equal to the common step: 99.05
- Total missing steps (gaps): 9,848
- Step counts: {'0 days 01:00:00': 57763, '0 days 03:00:00': 300, '0 days 02:00:00': 225, '0 days 06:00:00': 6, '0 days 05:00:00': 6, '0 days 04:00:00': 4, '0 days 08:00:00': 4, '0 days 07:00:00': 3}

### Largest gaps
| gap_starts_after    | gap_ends_at         | gap_length        |   missing_steps |
|:--------------------|:--------------------|:------------------|----------------:|
| 2020-01-01 05:00:00 | 2021-01-01 05:00:00 | 366 days 00:00:00 |            8783 |
| 2025-08-30 05:00:00 | 2025-09-02 20:00:00 | 3 days 15:00:00   |              86 |
| 2021-02-19 17:00:00 | 2021-02-20 20:00:00 | 1 days 03:00:00   |              26 |
| 2019-03-13 14:00:00 | 2019-03-13 23:00:00 | 0 days 09:00:00   |               8 |
| 2023-03-03 03:00:00 | 2023-03-03 12:00:00 | 0 days 09:00:00   |               8 |
| 2023-09-19 19:00:00 | 2023-09-20 03:00:00 | 0 days 08:00:00   |               7 |
| 2024-09-13 17:00:00 | 2024-09-14 01:00:00 | 0 days 08:00:00   |               7 |
| 2026-03-27 08:00:00 | 2026-03-27 16:00:00 | 0 days 08:00:00   |               7 |
| 2025-02-28 17:00:00 | 2025-03-01 01:00:00 | 0 days 08:00:00   |               7 |
| 2026-03-26 23:00:00 | 2026-03-27 06:00:00 | 0 days 07:00:00   |               6 |

## 3b. Coverage by year
|   year |   hours_with_data |   possible_hours |   coverage_pct |   raw_rows |
|-------:|------------------:|-----------------:|---------------:|-----------:|
|   2019 |              8545 |             8760 |           97.5 |       8545 |
|   2020 |                 6 |             8784 |            0.1 |          6 |
|   2021 |              8592 |             8760 |           98.1 |       8592 |
|   2022 |              8726 |             8760 |           99.6 |       8726 |
|   2023 |              8711 |             8760 |           99.4 |       8711 |
|   2024 |              8717 |             8784 |           99.2 |       8717 |
|   2025 |              8363 |             8760 |           95.5 |       8363 |
|   2026 |              6657 |             6802 |           97.9 |       6657 |

## 4. Missing values
|                    |   missing_count |   missing_pct |   non_missing |
|:-------------------|----------------:|--------------:|--------------:|
| precipitation_mm   |           57773 |         99.07 |           544 |
| wind_gust_kmh      |           56746 |         97.31 |          1571 |
| present_weather    |            4625 |          7.93 |         53692 |
| wind_direction_deg |            4435 |          7.6  |         53882 |
| visibility_m       |            3586 |          6.15 |         54731 |
| wind_speed_kmh     |              24 |          0.04 |         58293 |
| temperature_c      |               1 |          0    |         58316 |
| humidity_pct       |               2 |          0    |         58315 |
| dew_point_c        |               2 |          0    |         58315 |
| pressure_hpa       |               2 |          0    |         58315 |
| obs_count          |               0 |          0    |         58317 |

Note: a blank `present_weather` means no weather phenomenon was reported (or it was not reported); the two cannot be told apart in this file.

## 5. Plausibility range check (flagged, not altered)
| variable           |   plausible_min |   plausible_max |   observed_min |   observed_max |   outside_range |
|:-------------------|----------------:|----------------:|---------------:|---------------:|----------------:|
| temperature_c      |              -5 |              55 |           7    |          48    |               0 |
| dew_point_c        |             -20 |              40 |          -9.5  |          30    |               0 |
| humidity_pct       |               0 |             100 |           5.5  |         100    |               0 |
| pressure_hpa       |             850 |            1100 |         985    |        1025.5  |               0 |
| wind_speed_kmh     |               0 |             250 |           0    |          64.8  |               0 |
| wind_direction_deg |               0 |             360 |           0    |         360    |               0 |
| wind_gust_kmh      |               0 |             300 |          18.36 |          74.16 |               0 |
| precipitation_mm   |               0 |             300 |           0    |           0    |               0 |
| visibility_m       |               0 |          100000 |           0    |       10000    |               0 |

## 6. Summary statistics
|                    |   count |    mean |     std |    min |     25% |     50% |     75% |      max |
|:-------------------|--------:|--------:|--------:|-------:|--------:|--------:|--------:|---------:|
| temperature_c      |   58316 |   27.75 |    6.07 |   7    |   24.5  |   28    |   31.5  |    48    |
| dew_point_c        |   58315 |   17.08 |    7.15 |  -9.5  |   11.1  |   17.5  |   23.8  |    30    |
| humidity_pct       |   58315 |   57.47 |   22.53 |   5.5  |   39.5  |   59    |   75.5  |   100    |
| pressure_hpa       |   58315 | 1008.02 |    5.63 | 985    | 1003.5  | 1008    | 1013    |  1025.5  |
| wind_speed_kmh     |   58293 |    8.9  |    5.48 |   0    |    5.4  |    8.46 |   12.06 |    64.8  |
| wind_direction_deg |   53882 |  195.7  |  107.24 |   0    |   80    |  220    |  270    |   360    |
| wind_gust_kmh      |    1571 |   36.48 |    6.57 |  18.36 |   31.68 |   37.08 |   37.08 |    74.16 |
| precipitation_mm   |     544 |    0    |    0    |   0    |    0    |    0    |    0    |     0    |
| visibility_m       |   54731 | 3646.44 | 1100.85 |   0    | 3000    | 4000    | 4000    | 10000    |

## 7. Weather-code note
- Hours whose source weather code/text says thunderstorm: 640
- Candidate-label counts for 1/3/6-hour targets (counting only, no model):
|   horizon_h |   labelled_hours |   positive_hours |   positive_rate_pct |
|------------:|-----------------:|-----------------:|--------------------:|
|           1 |            58316 |              640 |                1.1  |
|           3 |            57488 |             1157 |                2.01 |
|           6 |            56718 |             1857 |                3.27 |
- These are CANDIDATE labels from the data provider. They are not validated thunderstorm targets, and rain is never assumed to be thunderstorm.
