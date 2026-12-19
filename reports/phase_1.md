# Phase 1 Report — 2023–2025 `DE_LU` Ingestion, Cleaning & EEG §51 Audit

> **Status**: PASS (`panel_de.parquet`: `26,304` rows, `1,701,216` bytes; `prices_15m_q4_2025_de.parquet`: `8,836` rows, `188,658` bytes; zero NaNs).

## 1. Ingestion & Checkpoint Telemetry

- **Run elapsed**: `0.24s`
- **API calls**: `0` | **Cache hits**: `108` (monthly checkpoints in gitignored `data/raw/{series}_{YYYY-MM}.parquet`, `±2h` UTC margin)
- **Provenance counts (`panel_de`)**: `{'entsoe': 26304}`
- **SMARD.de fallbacks triggered**: `0`

## 2. 2023–2025 `DE_LU` Day-Ahead Price & Fundamental Summary

| Year | Days | Hours | Mean | Median | Std | Min | P05 | P95 | Max | Mean Daily Spread | Mean Load (MW) | Mean Solar (MW) | Mean Wind On (MW) | Mean Wind Off (MW) | Mean Residual (MW) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2023 | 365 | 8,760 | 95.18 | 98.02 | 47.58 | -500.00 | 1.07 | 166.25 | 524.27 | 97.88 | 53,043.8 | 6,386.4 | 13,585.9 | 2,649.2 | 30,422.3 |
| 2024 | 366 | 8,784 | 78.51 | 79.57 | 52.73 | -135.45 | -0.01 | 143.25 | 936.28 | 111.20 | 53,154.6 | 7,345.1 | 12,843.5 | 2,967.3 | 29,998.6 |
| 2025 | 365 | 8,760 | 89.32 | 92.43 | 52.10 | -250.32 | -0.11 | 162.35 | 583.40 | 124.13 | 54,124.5 | 8,458.0 | 12,129.5 | 2,910.6 | 30,626.4 |

*All prices in `EUR/MWh`; pre-`2025-10-01` native `60min`, post-`2025-10-01` hourly mean of native `15min` SDAC MTU.*

## 3. Negative-Price Hours & EEG §51 Consecutive-Block Audit

| Period | Neg Hours (`<0`) | Share (%) | `<=0` Hours | Max Streak (h) | `>=4h` Blocks | `>=4h` Days | `>=3h` Blocks | `>=3h` Days | `>=2h` Blocks | `>=1h` Blocks |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2023 | 301 | 3.44% | 325 | 36 | 34 | 33 | 45 | 42 | 48 | 50 |
| 2024 | 457 | 5.20% | 519 | 18 | 57 | 56 | 69 | 68 | 80 | 90 |
| 2025 | 576 | 6.58% | 654 | 20 | 79 | 78 | 92 | 91 | 99 | 104 |
| **2023–2025** | **1334** | **5.07%** | **1498** | **36** | **170** | **167** | **206** | **201** | **227** | **244** |

> **Note on statutory context**: German EEG §51 rules depend on plant commissioning cohort: older cohorts (EEG 2021/2017) use multi-hour thresholds (`>=4h`/`>=6h`), 2023–Feb 24, 2025 cohorts follow EEG 2023's stepped hourly thresholds, and newly commissioned systems from February 25, 2025 onward (*Solarspitzengesetz*) lose market-premium eligibility from the first negative quarter-hour (with §51a extension). The table reports `>=4h`, `>=3h`, `>=2h`, and `>=1h` uniformly on the hourly panel; blocks spanning midnight count once in `Blocks` and contribute each overlapped calendar date to `Days`.

## 4. Q4 2025 Native 15-Minute vs 60-Minute Spread Comparison (`2025-10-01`..`2025-12-31`)

- **Coverage**: `92` local days (`2,208` hourly rows vs `8,836` 15-min rows, incl. `2025-10-26` DST fall-back extra 4 quarters)
- **Mean daily min–max spread (`60min` agg)**: `85.07 EUR/MWh` (median `67.96`)
- **Mean daily min–max spread (`15min` raw)**: `109.92 EUR/MWh` (median `91.47`)
- **Daily spread uplift (`15min` vs `60min`)**: **`+24.84 EUR/MWh` (`+29.20%`)**
- **15-min extremes**: min `-5.09`, max `508.38 EUR/MWh`; negative quarters: `199`
- **Within-hour range (15-min max − min)**: mean `20.64`, P95 `62.87`, max `264.84 EUR/MWh` (`736` hours `> 20 EUR/MWh`)

*Spread comparison measures raw price min–max envelope only; exact BESS arbitrage revenue uplift (H4a) is solved via MILP in Task 4.*

## 5. Missingness, DST & Data Quality Audit

- **DST events handled**: `dst_interp = 3` (23h spring-forward `02:00` midpoint), `dst_avg = 3` (25h fall-back `02:00` average of both UTC hours / 8 quarters)
- **Raw missing UTC hours (pre-fill)**: `{'price_da_eur_mwh': 0, 'load_forecast_mw': 2, 'solar_mw': 3, 'wind_onshore_mw': 3, 'wind_offshore_mw': 0}`
- **Partial quarter-hours (`1..3` of `4` obs/UTC hour)**: `{'da_prices_post_cutover': 0, 'load_forecast': 0, 'wind_solar_forecast': 0}`
- **Short gaps interpolated (`<=3h`)**: `3` hours flagged `short_gap_interp`
- **Long/boundary gaps (`>3h`)**: `0` hours flagged `long_gap_flag`
- **Q4 2025 15-min missing quarters (pre-fill)**: `0` (short=`0`, long=`0`)

### Short Gap Events (`<=3h`, Linearly Interpolated)

| Column | Start (`Europe/Berlin`) | End (`Europe/Berlin`) | Steps | Fill |
|---|---|---|---:|---|
| `load_forecast_mw` | `2023-10-29T00:00:00` | `2023-10-29T00:00:00` | 1 | `linear_interp` |
| `load_forecast_mw` | `2024-10-27T00:00:00` | `2024-10-27T00:00:00` | 1 | `linear_interp` |
| `solar_mw` | `2023-10-29T00:00:00` | `2023-10-29T00:00:00` | 1 | `linear_interp` |
| `solar_mw` | `2024-10-27T00:00:00` | `2024-10-27T00:00:00` | 1 | `linear_interp` |
| `solar_mw` | `2025-10-26T00:00:00` | `2025-10-26T00:00:00` | 1 | `linear_interp` |
| `wind_onshore_mw` | `2023-10-29T00:00:00` | `2023-10-29T00:00:00` | 1 | `linear_interp` |
| `wind_onshore_mw` | `2024-10-27T00:00:00` | `2024-10-27T00:00:00` | 1 | `linear_interp` |
| `wind_onshore_mw` | `2025-10-26T00:00:00` | `2025-10-26T00:00:00` | 1 | `linear_interp` |
