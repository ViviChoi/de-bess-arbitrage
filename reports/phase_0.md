# Phase 0 Report — Environment, Clean-Room LEAR Benchmark & ENTSO-E `DE_LU` Probe

> **Status**: PASS (all 4 smoke checks, `make check-app-env`, and 7/7 offline `pytest` tests passed with 0 warnings under `filterwarnings = ["error"]`).

## 1. Environment & Dual Dependency Isolation

- **Python**: `3.11.17` (`.venv` bootstrapped via `uv 0.13.8`, macOS `arm64`, `/opt/homebrew/opt/libomp/lib/libomp.dylib` present)
- **`pyproject.toml`**: `dependencies = []`, `requires-python = ">=3.11,<3.12"`, `license = "MIT"`, `setuptools>=77.0`
- **Web App (`requirements.txt`, strictly 5 exact-pinned packages)**:
  `numpy==2.4.6`, `pandas==2.3.3`, `plotly==7.2.0`, `pyarrow==26.0.1`, `streamlit==1.68.0`
- **Offline Pipeline (`requirements-pipeline.txt`, 12 disjoint exact-pinned packages)**:
  `entsoe-py==0.8.1`, `highspy==1.16.1`, `lightgbm==4.7.0`, `mlforecast==1.0.2`, `pyomo==6.11.0`, `pytest==9.2.0`, `python-dotenv==1.2.4`, `pyyaml==6.0.5`, `requests==2.34.2`, `scikit-learn==1.9.1`, `scipy==1.17.1`, `statsmodels==0.15.0`
- **Pin note**: `pandas==2.3.3` was selected over `pandas==3.1.2` because `utilsforecast 0.2.17` (pulled by `mlforecast 1.0.2`) emits `Pandas4Warning` on `df.rename(..., copy=False)` under `pandas 3.x` (see ADR-002 in `docs/DEVIATIONS.md`).
- **`make check-app-env`**: `check-app-env OK: web=['numpy', 'pandas', 'plotly', 'pyarrow', 'streamlit'] (5), pipeline=12 disjoint exact pins`

## 2. Reference Repositories (Gitignored Read-Only Checkouts)

| Repo | Path | Exact Commit SHA | Date | Notes |
|---|---|---|---|---|
| `EnergieID/entsoe-py` | `references/entsoe-py` | `2de114ce6dba908dcf7e02179278371514ffcd9b` | 2026-11-24 | MIT; verified `DE_LU` `sequence=1` & `QUARTER_MTU_SDAC_GOLIVE = 2025-10-01` (`Europe/Amsterdam`). |
| `jeslago/epftoolbox` | `references/epftoolbox` | `47d6e0629f65ebd19d3c12cb5689dbad0c2ea078` | 2025-10-25 | Read-only math verification only (zero code copied; see ADR-001 regarding mixed Apache-2.0 root / AGPL-3.0 file headers). |

## 3. Toolchain Smoke Check Results

### 3.1 `Pyomo + HiGHS` (`appsi_highs`) Minimal MILP
- Solver: `appsi_highs`
- Termination: `terminationcondition.optimal`
- Objective profit: `88.0 EUR` vs analytical `120 * 0.9 - 20 = 88.0 EUR` (abs error: `1.42e-14 EUR`)

### 3.2 `MLForecast + LightGBM` Fit & Predict (macOS `libomp`)
- Predictions returned: `24` (hourly horizon)
- Range: `[61.966, 79.707]`
- All finite: `true` (runtime `0.997s`, zero crashes)

### 3.3 Clean-Room MIT LEAR on Public Zenodo `DE.csv`
- Dataset cache: `data/raw/zenodo_DE.csv` (gitignored; `52,416` rows, columns `['Price', 'Ampirion Load Forecast', 'PV+Wind Forecast']`, `2012-01-09`..`2017-12-31`, `0` NaNs)
- Window: `2016-01-01`..`2016-01-28` (`28` test days, `calibration_window = 728` days, `247` features, `aic` two-step `LassoLarsIC` → `Lasso`)
- **Clean-room LEAR MAE**: **`4.4155 EUR/MWh`**
- **Clean-room LEAR RMSE**: **`6.3762 EUR/MWh`**
- **Weekly Naive MAE (Tue–Fri `D-1`, Sat–Mon `D-7`)**: `6.4188 EUR/MWh`
- **rMAE vs Naive**: **`0.6879`** (`31.2%` MAE reduction)
- Elapsed: `2m 02.96s` (~`4.4s/day` incl. warm-up; single-day profile `0.05s` LARS + `0.08s` Lasso per hour)
- **Caveat / comparison context**: This smoke verifies a **28-day winter holiday slice** (including New Year's Day `2016-01-01`), whereas Lago et al. (2021) reports ~`3.6–4.3 EUR/MWh` DE MAE over the full 2-year (731-day) test set; full 2025 DE-LU evaluation runs in Task 3.

### 3.4 Live 2-Day ENTSO-E `DE_LU` API Probe
- Token loaded from gitignored `.env` via `python-dotenv` (`token_present: true`, never printed or logged; `securityToken` query-param redaction enabled).
- Observed server latency: `~20s/query` (`1m 58.57s` total for 6 calls; `http_timeout_seconds` raised to `60` in `config.yaml`).

| Window (`Europe/Berlin`) | Series | Rows | Native Resolution | Columns | NaNs | Summary Range |
|---|---|---:|---|---|---:|---|
| `2025-10-15`..`2025-10-17` (post-cutover) | `query_day_ahead_prices` | `192` | `15min` | Series (`Price`) | `0` | `68.12`–`354.61 EUR/MWh` (mean `122.86`) |
| `2025-10-15`..`2025-10-17` (post-cutover) | `query_load_forecast` | `192` | `15min` | `Forecasted Load` | `0` | `43,477.4`–`67,134.9 MW` |
| `2025-10-15`..`2025-10-17` (post-cutover) | `query_wind_and_solar_forecast` | `192` | `15min` | `Solar`, `Wind Offshore`, `Wind Onshore` | `0` | max Solar `18,891.0`, Onshore `11,467.8`, Offshore `5,444.8 MW` |
| `2025-06-01`..`2025-06-03` (pre-cutover) | `query_day_ahead_prices` | `48` | `60min` | Series (`Price`) | `0` | `-20.41`–`245.37 EUR/MWh` (mean `63.31`) |
| `2025-06-01`..`2025-06-03` (pre-cutover) | `query_load_forecast` | `192` | `15min` | `Forecasted Load` | `0` | `35,628.4`–`62,216.7 MW` |
| `2025-06-01`..`2025-06-03` (pre-cutover) | `query_wind_and_solar_forecast` | `192` | `15min` | `Solar`, `Wind Offshore`, `Wind Onshore` | `0` | max Solar `31,990.3`, Onshore `16,018.1`, Offshore `5,237.9 MW` |

## 4. Operational Implications for Tasks 2–3
1. **Task 2 Ingestion**: Monthly checkpointed caching with `timeout >= 60s` and 3× exponential backoff is essential given ENTSO-E's ~`20s/query` latency; `SMARD.de` (`HTTP 200` in `0.50s`) is confirmed reachable as emergency fallback only.
2. **Task 2 Aggregation**: Pre-`2025-10-01` DA prices arrive at `60min` while load and wind/solar forecasts arrive at `15min` throughout 2025; post-`2025-10-01` DA prices switch natively to `15min` (preserving raw Q4 2025 `prices_15m_q4_2025_de.parquet` and averaging to hourly for `panel_de.parquet`).
3. **Task 3 `lear_short` (`84d`)**: Because `n_samples = 77 <= n_features = 319`, `LEARModel` automatically routes `p >= n` windows through causal `TimeSeriesSplit` `LassoCV` rather than `LassoLarsIC` (which requires `p < n` in `scikit-learn >= 1.2`).
