# Implementation Plan — `01_DE_bess_arbitrage`

> Pure Germany `DE-LU` Track 1 (Market & Optimization ~70% + BESS Physics ~30%): End-to-end 2023–2025 ENTSO-E `DE-LU` day-ahead arbitrage & stochastic optimization workbench featuring clean-room `LassoLarsIC` LEAR, `MLForecast + LightGBM` physical fundamentals forecasting, Online EWA adaptive ensembling, 20-scenario first-stage CVaR80 `Pyomo + HiGHS` MILP, 2024→2025 EEG §51 negative-price shift, Q4 2025 SDAC 15-minute MTU uplift, and a 5-page English interactive Streamlit + Plotly cockpit.

## Global Constraints
- **Pure Germany Single-Country Scope**: Strictly `DE_LU` (`Europe/Berlin`) only — zero non-German bidding zones.
- **Zero Wheel-Reinvention & Clean MIT Licensing**: `entsoe-py` (MIT), clean-room `sklearn.linear_model.LassoLarsIC` LEAR (~60 lines per Lago et al. 2021; **NEVER copy any AGPL-3.0 `epftoolbox` code**), `MLForecast` + `lightgbm`, `Pyomo + HiGHS` (`appsi_highs` / `highs`), `Plotly`.
- **Strict Secret Protection**: Load `ENTSOE_API_KEY` strictly from gitignored `.env` via `python-dotenv` / environment variable; NEVER echo, log, print, pass via CLI args, or commit secrets; commit `.env.example` only.
- **Strict Walk-Forward OOS Time-Lock**: All features, `LightGBM` hyperparameters, EWA learning rate $\eta$ & `shrinkage = 0.15`, and CVaR parameters calibrated strictly on **2023–2024** (covering both 2024 summer & winter) and frozen into `config.yaml` & `docs/OOS_LOCK.md` with SHA-256 lock hash BEFORE evaluating 2025. Zero post-hoc retuning on 2025!
- **Dual Dependency Isolation**: `pyproject.toml` `dependencies = []`, `setuptools>=77.0`, `requires-python = ">=3.11,<3.12"`; root `requirements.txt` contains strictly 5 exact-pinned web packages (`numpy`, `pandas`, `plotly`, `pyarrow`, `streamlit`) verified by `make check-app-env`; `app/` imports ONLY stdlib + those 5 packages (ZERO `entsoe`, `pyomo`, `highspy`, `lightgbm`, `mlforecast`, `sklearn`, `scipy`, `statsmodels`, `dotenv`, `yaml`, `requests`, `de_bess`, or `.env` reads!).
- **Data Budget & Local-Only Hygiene**: `data/processed/` strictly `< 10 MB` with zero NaNs, `float64` filter keys, and fixed-point byte-exact `kpis_summary.json`; zero `<local-user-home>/...` paths in any tracked file; **NEVER run `gh repo create` or `git push`**.

---

### Task 1: Environment, Clean-Room LEAR Zenodo Benchmark, Toolchain Smoke & 2-Day ENTSO-E `DE_LU` Probe

**Files to create:**
- `LICENSE` (MIT, Copyright 2026 Jiawen)
- `pyproject.toml` (`dependencies = []`, `setuptools>=77.0`, `requires-python = ">=3.11,<3.12"`, `license = "MIT"`, package `de_bess` under `src/`, `filterwarnings` clean)
- `requirements.txt` (strictly 5 exact-pinned web packages ONLY: `numpy`, `pandas`, `plotly`, `pyarrow`, `streamlit`)
- `requirements-pipeline.txt` (exact-pinned offline packages disjoint from web list: `entsoe-py`, `scikit-learn`, `mlforecast`, `lightgbm`, `pyomo`, `highspy`, `scipy`, `statsmodels`, `pytest`, `python-dotenv`, `pyyaml`, `requests`)
- `Makefile` (`install`, `smoke`, `probe`, `test`, `all`, `app`, hardened `check-app-env` with `with open(...)`, strict PEP-440 exact-pin regex, and explicit `sys.exit(...)`)
- `config.yaml` (single source of truth: 2023–2025 `DE_LU` `Europe/Berlin`, battery `1 MW / 2 MWh`, `ideal` `RTE=90%/c_deg=0` & `realistic` `RTE=85%/c_deg=20`, sensitivity grid `c_deg=[0,10,20,30] × cycles=[1.0,1.5,2.0]`, CVaR `20` scenarios / `alpha=0.80` / `beta`, LEAR windows `84`/`721`, EWA shrinkage `0.15`, solver `appsi_highs` / `highs`)
- `config/benchmarks_de.yaml` (honest public German 2h BESS full-stack vs DA-only context referencing Modo Energy / Enspired / `regelleistung.net` order-of-magnitude benchmarks without fabricating unverified decimals)
- `src/de_bess/__init__.py`, `src/de_bess/config.py`, `src/de_bess/smoke_check.py`
- `src/de_bess/models/__init__.py`, `src/de_bess/models/lear.py` (clean-room MIT `sklearn.linear_model.LassoLarsIC` LEAR implementation per Lago et al. 2021 — zero AGPL code copied!)
- `docs/REFERENCES.md` (recording exact git SHAs of shallow clones in gitignored `references/entsoe-py` and `references/epftoolbox`, Zenodo `DE.csv` DOI, EEG §51, SDAC 15-min MTU, Modo/Enspired context)
- `docs/DEVIATIONS.md` (initial ADRs: clean-room MIT LEAR, dual dependency isolation, ENTSO-E 15-min resolution & SMARD fallback policy)
- `reports/phase_0.md`
- `tests/test_smoke_env.py`

**Requirements:**
1. Bootstrap `.venv` (`uv venv --python /opt/homebrew/bin/python3.11`) and install `requirements.txt` + `requirements-pipeline.txt` + `--no-deps -e .`.
2. Shallow-clone `EnergieID/entsoe-py` and `jeslago/epftoolbox` into gitignored `references/` (verify `git check-ignore -v references/`), inspect `entsoe-py`'s `DE_LU` 15-min handling and `epftoolbox`'s LEAR lag math (read-only verification, zero code copied), and record exact commit SHAs in `docs/REFERENCES.md`.
3. Run all 4 toolchain smoke checks (`src/de_bess/smoke_check.py`):
   - `Pyomo + HiGHS` (`appsi_highs`) minimal MILP returning `optimal`
   - `MLForecast + LightGBM` minimal fit & predict smoke (confirming macOS `libomp` works cleanly!)
   - Clean-room `src/de_bess/models/lear.py` verified on public Zenodo `DE.csv` (cached in gitignored `data/raw/`, 28-day test window, `calibration_window = 364*2`), logging MAE vs Lago et al. (2021) DE benchmark in `reports/phase_0.md`
   - Live 2-day ENTSO-E `DE_LU` API probe (`query_day_ahead_prices`, `query_load_forecast`, `query_wind_and_solar_forecast` using `.env` `ENTSOE_API_KEY` without ever printing the key!) confirming token validity, exact columns (`Solar`, `Wind Onshore`, `Wind Offshore`), and native 15-minute resolution!
4. Verify `make check-app-env`, `git ls-files | grep -E "^\.env$|^references/"` == `0`, and `.venv/bin/pytest -v tests/test_smoke_env.py` (`0` warnings), then commit cleanly on `feat/de-bess-arbitrage`.

---

### Task 2: 2023–2025 `DE_LU` ENTSO-E Monthly Checkpointed Ingestion, Cleaning & EEG §51 Audit

**Files to create:**
- `src/de_bess/data/__init__.py`
- `src/de_bess/data/entsoe_client.py` (monthly checkpointed `series × month` atomic Parquet cache in gitignored `data/raw/` via `NamedTemporaryFile` + `os.replace`, `resolve_within_repo`, exponential backoff retry 3×, bounded timeout, zero secret logging, automatic fallback to official German `SMARD.de` API ONLY if ENTSO-E is unavailable for extended outage)
- `src/de_bess/data/cleaning.py` (fetches `2023-01-01 00:00` .. `2026-01-01 00:00` `Europe/Berlin` with `±2h` UTC margins = `1,096` local days = strictly **`26,304` hourly rows**; preserves raw Q4 2025 15-min DA in `data/processed/prices_15m_q4_2025_de.parquet` [`8,836` rows incl. Oct 25h DST day]; splits `solar_mw`, `wind_onshore_mw`, `wind_offshore_mw`, computes `wind_total_mw`, `ren_total_mw`, `residual_load_mw`, `residual_load_ramp_mw`; DST `dst_avg`/`dst_interp`; short gaps `<= 3h` `short_gap_interp`, long gaps `> 3h` logged & flagged `long_gap_flag`; physical bounds `price ∈ [-500, 4000]`, `load > 0`, `wind/solar >= 0`; outputs tz-naive `Europe/Berlin` zero-NaN `data/processed/panel_de.parquet`)
- `data/processed/panel_de.parquet` (`26,304` rows, zero NaNs, compact `zstd` `< 3 MB`)
- `data/processed/prices_15m_q4_2025_de.parquet` (`8,836` rows, zero NaNs, `< 0.5 MB`)
- `tests/test_data_cleaning.py` (TDD: DST 23h/25h, `2025-10-01` 15-min DA aggregation & raw Q4 retention, residual load & ramp identity, gap flagging `<=3h` vs `>3h`, physical bounds, cache-hit = `0` API calls, path containment, persisted 26,304-row & 8,836-row invariants)
- `reports/phase_1.md` (2023/2024/2025 price distribution, negative-price hours, consecutive `>= 4h` negative-price blocks & days echoing German EEG §51, Q4 2025 15-min vs 60-min intraday spread comparison, missingness & quality audit)

**Requirements:**
1. Follow strict TDD (`tests/test_data_cleaning.py` RED → implement to GREEN).
2. Run live 2023–2025 ingestion cleanly into gitignored `data/raw/` (verify warm re-run = `0` API calls) and persist zero-NaN Parquets.
3. Verify `.venv/bin/pytest -v` (`0` warnings) and commit cleanly.

---

### Task 3: 7-Model Forecasting Arena, Physical Ablation, Online EWA, 2024 OOS Lock & Zero-Leakage Gate

**Files to create / update:**
- `src/de_bess/models/lear.py` (extend clean-room LEAR supporting `lear_vanilla` [721d, merged `load_forecast`, `ren_total`], `lear_short` [84d, split `load_forecast`, `solar`, `wind_total`], `lear_long` [721d, split `load_forecast`, `solar`, `wind_total`])
- `src/de_bess/models/lgbm_mlf.py` (`MLForecast` + `lightgbm` cross-hour global tree model using strictly `D-1 12:00 CET` causal features: `hour`, `dow`, `month`, split `solar`/`wind_onshore`/`wind_offshore`, `load_forecast`, `residual_load`, `residual_load_ramp`, `D-1`/`D-2`/`D-7` price lags & `D-1` intraday spread; retrained weekly every 7 days)
- `src/de_bess/models/ensemble.py` (`naive` standard EFP rule [Tue–Fri `D-1`, Sat–Mon `D-7`], `ens_equal`, `ens_ewa` Online EWA using strictly `<= D-1` rolling MAE with `shrinkage = 0.15` toward equal weight, hourly 3-expert disagreement std, trailing 60-day `<= D-1` 24h residual vectors producing `[P10, P50, P90]`, daily Confidence Score, and deterministic 20-scenario residual pool preserving intraday correlation, plus MAE/RMSE/rMAE/Spread MAE/Pinball/Multivariate Diebold-Mariano test + sMAPE negative-price caveat)
- `docs/OOS_LOCK.md` (calibrated strictly on **2023–2024** data covering 2024 summer & winter, zero 2025 rows touched during tuning! Locks LightGBM hyperparams, EWA `eta` & `shrinkage`, CVaR params, and canonical SHA-256 hash into `config.yaml` & `docs/OOS_LOCK.md`)
- `tests/test_no_leakage.py` (TDD: mutating day `D`'s realized `price_da_eur_mwh` changes ALL 7 models' day-`D` forecasts, EWA weights, `[P10, P50, P90]` quantiles, and 20-scenario pool by strictly **`0.0`**; verifies `lear_long` `rMAE < 1.0`, DM test math, and OOS lock SHA-256 integrity)
- `reports/phase_2.md` (2024 OOS validation + 2025 365-day forecast arena audit: MAE, RMSE, rMAE, Spread MAE, Pinball, Multivariate DM p-values, ablation `lear_vanilla` vs `lear_long` vs `lgbm` vs `ens_equal` vs `ens_ewa`, sMAPE caveat)

**Requirements:**
1. Calibrate ALL hyperparameters strictly on 2023–2024 and freeze SHA-256 into `config.yaml` & `docs/OOS_LOCK.md` BEFORE generating 2025 out-of-sample forecasts!
2. Verify `tests/test_no_leakage.py` strict `0.0` delta and `lear_long` `rMAE < 1.0`.
3. Run `.venv/bin/pytest -v` (`0` warnings) and commit cleanly.

---

### Task 4: Pyomo+HiGHS Deterministic/CVaR80 Stochastic MILP, Full 2025 Pipeline, Q4 15m & H1–H4 Verdicts

**Files to create:**
- `src/de_bess/optimization/__init__.py`
- `src/de_bess/optimization/milp.py` (`Pyomo + HiGHS` `appsi_highs` reusable daily solver supporting:
  - Rolling-Horizon deterministic MILP (`ideal` `RTE=90%/c_deg=0` with `-1e-4` tie-breaker & `realistic` `RTE=85%/c_deg=20`, binary exclusivity `u_t`, daily cycle cap `max_daily_cycles`, cross-day SOC carry-over with `v_end` = `<= D-1` 7-day mean DA price, plus `daily_reset` ablation)
  - `rule_quantile` (`<= D-1` 7-day 20%/80% quantile threshold rule baseline)
  - **20-scenario first-stage locked CVaR80 stochastic MILP (`stochastic_ewa`)** maximizing `E[net_profit] - beta * CVaR80_shortfall` with single unified physical schedule `(p_ch_t, p_dis_t)` across all 20 scenarios!
  - Native 15-minute MTU solver (`dt = 0.25h`, `96` steps/day; `100` steps on 25h DST fall-back day!) for Q4 2025 `perfect_foresight` upper bound AND `D-1` same-quarter persistence lower bound!
  - Exact real-price settlement evaluator!)
- `src/de_bess/pipeline.py` (single CLI `python -m de_bess.pipeline` / `make all`, runtime OOS SHA-256 verification, zero unnecessary API calls on warm caches!)
- `data/processed/` lightweight outputs (`< 10 MB` total including `panel_de` & `prices_15m_q4`, zero NaNs, `float64` filter keys, fixed-point byte-exact `kpis_summary.json`):
  - `forecasts_de.parquet` (2025 `8,760`h × 7 models + `[P10, P50, P90]` + expert std + realized price)
  - `ewa_weights_de.parquet` (`365` days × 3 expert weights + daily Confidence Score)
  - `dm_matrix_de.parquet` (Multivariate Diebold-Mariano test statistic & p-value matrix across all 7 models)
  - `annual_performance_de.parquet` (10 strategies × `realistic` / `ideal` + `daily_reset` ablation: net EUR/MW/yr, capture rate vs PF, EFC, gross DA, wear cost, MAE/rMAE/Spread MAE/Pinball!)
  - `daily_dispatch_2025_de.parquet` (`365`d × strategies × regimes + matched-`soc_init` daily dominance verification `0` violations!)
  - `hourly_dispatch_2025_de.parquet` (`8,760`h for key strategies `perfect_foresight`, `ens_ewa`, `stochastic_ewa`, `lear_long`, `rule_quantile` under `realistic` & `ideal` — compact `zstd`!)
  - `cycling_frontier_de.parquet` (`c_deg ∈ [0, 10, 20, 30]` × `max_daily_cycles ∈ [1.0, 1.5, 2.0]` as `float64`!)
  - `de_2024_vs_2025.parquet` (monthly & annual 2024 vs 2025 PF revenue, negative-price hours, EEG §51 `>= 4h` blocks, mean daily spread)
  - `q4_15m_uplift_de.parquet` (Q4 2025 `15m` vs `60m` across `perfect_foresight` upper bound & `D-1` persistence lower bound under `realistic` & `ideal`)
  - `failure_matrix_de.parquet` (monthly, seasonal, weekday/weekend, and physical weather regime [PV Deep Negative / Winter *Dunkelflaute* Spike / Normal Low-Vol] capture rate + failure flags `< 65%` or `< rule_quantile`)
  - `trader_postmortems_de.json` (editable external JSON storing Top 3 best & 3 worst/failure days with physical fundamentals & trader commentary for Page 5!)
  - `hypotheses_verdicts.parquet` & fixed-point byte-exact `kpis_summary.json`
- `tests/test_dispatch.py` & `tests/test_pipeline_outputs.py` (all Stage 3 & Stage 4 hard gates: SOC `[0,1]`, constant-price zero action, exact 2-price analytical profit `< 1e-4`, `-150 EUR/MWh` zero simultaneous charge/discharge, noisy thin-spread `stochastic_ewa` cycle reduction, `optimal` on all solves, `0` matched-SOC daily dominance violations, `EFC <= 365 * max_daily_cycles`, `< 10 MB`, exact fixed-point `st_size`, `float64` filter keys, zero `/Users/` leaks!)
- `reports/phase_3.md`, `reports/phase_4.md` (honest H1–H4 verdicts + "MAE ranking vs Capture Rate ranking decoupling" deep dive!)

**Requirements:**
1. Follow strict TDD for `tests/test_dispatch.py` RED → GREEN.
2. Run `.venv/bin/python -m de_bess.pipeline` end-to-end and verify ALL acceptance gates & `< 10 MB` budget.
3. Run `.venv/bin/pytest -v` (`0` warnings) and commit cleanly.

---

### Task 5: 5-Page English Interactive Streamlit + Plotly `DE-LU` Cockpit & Real Browser QA

**Files to create:**
- `.streamlit/config.toml` (`#0F4C81`, `#FFFFFF`, `#F6F8FA`, `#1F2937`, `sans serif`, `headless = true`, `gatherUsageStats = false`)
- `app/utils.py` (strictly stdlib + `{numpy, pandas, plotly, pyarrow, streamlit}`; `@st.cache_data`; Okabe-Ito palette; `plotly_white`; `safe_text()` + `_ALLOWED_CARD_COLORS`; `render_html_table()`; shared DA-only vs full-stack honesty banner; verbatim footer `"Data: ENTSO-E Transparency Platform (DE-LU). Built with Pyomo, HiGHS, MLForecast & Plotly. MIT License"`)
- `app/Home.py` — Page 1: *DE-LU Executive Cockpit* (interactive `Realistic vs Ideal`, `c_deg`, `max_daily_cycles` frontier controls, KPI strip with verified `delta_color`, H1–H4 scorecard, monthly revenue chart, German DA-only vs Full-Stack Reality Check from `kpis_summary.json`!)
- `app/pages/1_Daily_and_Uncertainty_Inspector.py` — Page 2: *Daily & Uncertainty Inspector* (2025 date picker + 4 extreme-day presets [Best Day / Worst Failure Day / Deep Negative PV Day / Winter *Dunkelflaute* Spike], synchronized 3-row chart: Prices & `[P10, P90]` band / Deterministic `ens_ewa` vs 20-Scenario CVaR `stochastic_ewa` dispatch & SOC / Solar+Wind+Load fundamentals)
- `app/pages/2_Model_Arena_and_Failure_Regimes.py` — Page 3: *Model Arena & Failure Regimes* (MAE/rMAE/Spread MAE/Pinball vs Net Revenue & Capture Rate decoupling, Multivariate DM heatmap with WCAG contrast, Monthly & Physical Regime Failure Matrix heatmap, Online EWA 365-day weight evolution!)
- `app/pages/3_German_Market_Dynamics.py` — Page 4: *German Market Dynamics (2024 vs 2025 EEG §51, Q4 15-min MTU & Cycling Frontier)* (2024 vs 2025 negative prices & EEG §51 blocks, Q4 15-min vs 60-min uplift showing BOTH PF upper bound & persistence lower bound, `c_deg × max_daily_cycles` Revenue vs Cycling Frontier!)
- `app/pages/4_Traders_Post_Mortem_Notes.py` — Page 5: *Trader's Post-Mortem Notes* (Top 3 Best & 3 Worst/Failure days loaded from `data/processed/trader_postmortems_de.json` with overlaid price + renewable/load fundamentals + escaped trader commentary!)
- `tests/test_app_imports.py` (AST strict 5-package allowlist + zero relative/dynamic/dangerous imports, zero hardcoded KPIs / `/Users/` paths, `AppTest` on all 5 pages + interactive controls + `MetricColor` checks)
- `docs/screenshots/{home,daily_uncertainty,model_arena,german_dynamics,trader_notes}.png` (5 crisp **full-page** real-Chrome screenshots `y=0` through verbatim footer visually verified via `read_file`, zero `CONNECTING`, zero truncation!)
- `reports/phase_5.md` (relative `../docs/screenshots/*.png` links)

**Requirements:**
1. Cold start `< 5s`, HTTP 200, full-page visual verification of all 5 PNGs via `read_file`, zero stray Streamlit processes.
2. Run full `.venv/bin/pytest -v` (`0` warnings) and commit cleanly.

---

### Task 6: Recruiter-Grade English README, Project Digest & Clean 5-Package Deployment Check

**Files to create / update:**
- `README.md` (recruiter-grade English report for Enspired / Entrix / Suena / Statkraft / RWE / Axpo / Modo Energy: 1-sentence positioning, 5 embedded full-page screenshots, H1–H4 verdicts, Ideal vs Realistic 10-strategy table, Q4 15m uplift & 2024 vs 2025 EEG §51 highlights, exact GitHub-compatible LaTeX equations for LEAR / Online EWA / Rolling-Horizon MILP / 20-Scenario CVaR80, honest German market limits [DA-only vs full-stack IDC/FCR/aFRR, fixed volume vs EPEX step limit orders, Fleet Cannibalization], `<= 5` commands quickstart, repo tree, MIT license & references; NO fabricated remote URL)
- `docs/DEVIATIONS.md`, `docs/REFERENCES.md`, `docs/OOS_LOCK.md` (finalized & mutually consistent)
- `docs/PROJECT_DIGEST.json` (`schema_version: "1.0.0"`, strict JSON, exact KPIs, H1–H4 verdicts, verified `src/de_bess/...:start-end` `equation_anchors`, extreme days & failure regimes, ADRs, known limits, exact file/screenshot byte sizes)
- `reports/phase_6.md`

**Requirements:**
1. Verify clean deployment readiness in `/tmp/venv_de_bess_app_check` with ONLY root `requirements.txt` (5 packages, zero `entsoe`/`pyomo`/`lightgbm`/`mlforecast`), confirm `< 5s` boot, HTTP 200, and all 5 pages zero exceptions, then shut down server and delete `/tmp/venv_de_bess_app_check`.
2. Verify `git ls-files | grep -E "^(\.env|references/|data/raw/|study/|\.superpowers/)" | wc -l` == `0`, `git remote -v` empty, `data/processed/` `< 10 MB`, `make check-app-env` passes, `git grep` for `<local-user-home-prefix>` == `0`, and full `.venv/bin/pytest -v` passes with `0` warnings.
3. **DO NOT run `gh repo create` or `git push`** — keep 100% local on `feat/de-bess-arbitrage`. Commit cleanly.
