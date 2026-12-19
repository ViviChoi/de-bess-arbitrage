# References & Verification Sources

> All external repositories under `references/` are gitignored, read-only verification checkouts. Zero third-party source code is copied into `src/de_bess/`.

## Shallow-Cloned Reference Repositories (Read-Only Inspection)

| Repository | Local Path (gitignored) | Upstream License | Exact Commit SHA | Commit Date | Inspection Scope |
|---|---|---|---|---|---|
| `EnergieID/entsoe-py` | `references/entsoe-py` | MIT (`LICENSE.md`) | `2de114ce6dba908dcf7e02179278371514ffcd9b` | 2026-11-24 | Verified `DE_LU` EIC (`10Y1001A1001A82H`, `Europe/Berlin`), `sequence=1` SDAC DA query, `QUARTER_MTU_SDAC_GOLIVE = 2025-10-01` (`Europe/Amsterdam`), and `query_load_forecast` / `query_wind_and_solar_forecast` parsers. |
| `jeslago/epftoolbox` | `references/epftoolbox` | Repo root `LICENSE` states Apache-2.0, while source headers (`_lear.py`, `_dm.py`, `_wrangling.py`) state AGPL-3.0 (see ADR-001) | `47d6e0629f65ebd19d3c12cb5689dbad0c2ea078` | 2025-10-25 | Read-only math verification of LEAR lag layout (`D-1, D-2, D-3, D-7` prices; `D-1, D-7, D` exogenous; 7 weekday indicators), invariant `arcsinh`/median-MAD scaling, weekly naive rule, and multivariate DM test formula. **Zero code copied.** |

## Academic & Benchmark Literature

1. **Lago, J., Marcjasz, G., De Schutter, B., & Weron, R. (2021).** *Forecasting day-ahead electricity prices: A review of state-of-the-art algorithms, best practices and an open-access benchmark.* Applied Energy, 293, 116983. DOI: `https://doi.org/10.1016/j.apenergy.2021.116983`
2. **Lago et al. (2021) Open-Access Dataset (`DE.csv`).** Zenodo Record `4624805`: `https://zenodo.org/records/4624805/files/DE.csv` (DOI: `10.5281/zenodo.4624805`). Cached strictly in gitignored `data/raw/zenodo_DE.csv` for Task 1 clean-room LEAR verification.
3. **Rockafellar, R. T., & Uryasev, S. (2000).** *Optimization of conditional value-at-risk.* The Journal of Risk, 2(3), 21–41. DOI: `https://doi.org/10.21314/JOR.2000.038` — Linear programming representation of CVaR used in `StochasticCVaRSolver` (`src/de_bess/optimization/milp.py`).
4. **Cesa-Bianchi, N., & Lugosi, G. (2006).** *Prediction, Learning, and Games.* Cambridge University Press. ISBN: `978-0-521-84108-5`, DOI: `https://doi.org/10.1017/CBO9780511546921` — Theoretical foundation for the exponentially weighted average (EWA) online forecaster (`src/de_bess/models/ensemble.py`).

## Market Data & Regulatory Context

- **ENTSO-E Transparency Platform (`DE-LU`)**: `https://transparency.entsoe.eu/` — Primary source for day-ahead auction prices, day-ahead load forecasts (`A01`), and wind/solar generation forecasts (`A01`).
- **SDAC 15-Minute MTU Go-Live (`2025-10-01`)**: Transition from 60-minute to 15-minute Single Day-Ahead Coupling delivery intervals (`Europe/Amsterdam` business-day boundary; verified in `entsoe-py` `QUARTER_MTU_SDAC_GOLIVE`).
- **German EEG §51 (Negative-Price Market Premium Rules)**: Statutory context motivating the 2024 vs 2025 audit of negative-price hours and consecutive `>= 4h` negative-price blocks in `DE_LU`.
- **German Reserve & Multi-Market Context**:
  - `https://www.regelleistung.net/` (official TSO FCR/aFRR/mFRR platform; excluded from DA-only scope).
  - `https://modoenergy.com/` (public qualitative European 2h BESS revenue-stack commentary).
  - `https://www.enspired-trading.com/` (public qualitative commentary on German DA + IDC + ancillary co-optimization).
- **SMARD.de (Bundesnetzagentur)**: `https://www.smard.de/` — Designated official fallback ONLY if ENTSO-E experiences an extended outage.

## Core Open-Source Runtime Stack

- `entsoe-py` (MIT), `scikit-learn` (BSD-3-Clause), `mlforecast` (Apache-2.0), `lightgbm` (MIT), `pyomo` (BSD-3-Clause), `highspy` (MIT), `scipy` (BSD-3-Clause), `statsmodels` (BSD-3-Clause), `numpy` (BSD-3-Clause), `pandas` (BSD-3-Clause), `pyarrow` (Apache-2.0), `plotly` (MIT), `streamlit` (Apache-2.0).
