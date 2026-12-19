# Phase 6 Report — Recruiter-Grade README, Project Digest & Clean 5-Package Deployment Verification

> **Status**: PASS — `README.md`, `docs/PROJECT_DIGEST.json` (`68,494` bytes, `schema_version: "1.0.0"`, `14` verified code anchors), `docs/DEVIATIONS.md` (`ADR-007`, `ADR-008`), and `docs/REFERENCES.md` (Rockafellar & Uryasev 2000; Cesa-Bianchi & Lugosi 2006) are finalized and mutually consistent with untouched frozen `docs/OOS_LOCK.md` (`SHA-256: 726b31495c799d44c10b2391e1d8d6b44b0d99d33daacdca0a768fe44c361b54`). Isolated 5-package clean-venv deployment check booted in **`0.635s`** (`HTTP 200`, `< 5s`) with `0` exceptions across all `5` pages and was cleanly torn down. Full test suite: **`56 passed in 60.43s` (`0` warnings)**.

## 1. Deliverables Updated / Created

| File | Summary |
|---|---|
| [`README.md`](../README.md) | Recruiter-grade English report for European BESS / power trading desks (Enspired, Entrix, Suena, Statkraft, RWE, Axpo, Modo Energy): 1-sentence positioning, `Local-Only Pending Release` badge & notice (zero fabricated GitHub / Streamlit Cloud URLs), all `5` embedded full-page Chrome screenshots, pre-registered `H1–H4` verdicts (`MIXED`/`MIXED`/`FAIL`/`PASS`/`PASS`), complete `10`-strategy Ideal vs Realistic table + `daily_reset` ablation + MAE vs Capture decoupling (`lgbm` `#5/7` MAE → `#2/7` Spread MAE → `#3/8` deterministic non-oracle revenue), `2024 → 2025` EEG §51 structural shift + Q4 2025 SDAC `15m` vs `60m` uplift (92d, 91d non-DST, `2025-10-26` DST audit), exact GitHub-compatible LaTeX `$$...$$` equations (Clean-Room LEAR, Online EWA, Rolling-Horizon MILP, 20-Scenario First-Stage Locked CVaR80), honest German market boundaries & caveats, `5`-command Quickstart, repo tree, MIT license & clean-room attribution. |
| [`docs/PROJECT_DIGEST.json`](../docs/PROJECT_DIGEST.json) | Strict JSON (`allow_nan=False`, `schema_version: "1.0.0"`, `68,494` bytes, zero local home paths, zero secrets): `publication_status: "local_only_pending_release"`, `oos_lock` SHA-256, `config_summary`, `h1_h4_verdicts`, `annual_results_2025` (4 regime×horizon blocks, MAE decoupling, CVaR80 tail risk under both worst-18d and `<= P05` 19d definitions, `c_deg=20` frontier, dominance audit), `key_statistical_tests` (`dm_matrix_de.parquet`, 80% empirical coverage `77.75%`, `sMAPE` slices), `q4_15m_uplift`, `de_2024_vs_2025`, `extreme_days_and_failure_regimes` (incl. `2025-12-03` CVaR80 cash vs total-value reconciliation), `14` verified `src/de_bess/...:<start>-<end>` `equation_anchors`, `ADR-001`..`ADR-008`, `known_limitations`, `benchmarks_de`, and exact `artifacts_inventory` (`4,941,207` data bytes + `5` PNG byte sizes & pixel dimensions). |
| [`docs/DEVIATIONS.md`](../docs/DEVIATIONS.md) | Appended **ADR-007** (Persistent `AppsiHighs`, First-Stage Locked Rockafellar-Uryasev CVaR80, Matched-SOC Daily Dominance, `rev_60m_nonpositive` Guard & 91-Day Non-DST Check) and **ADR-008** (5-Page Streamlit Cockpit Isolation, XSS Escaping, `float64` Frontier Keys & Real-Chrome QA). |
| [`docs/REFERENCES.md`](../docs/REFERENCES.md) | Added verified citations for Rockafellar & Uryasev (2000, *The Journal of Risk* 2(3):21–41, `10.21314/JOR.2000.038`) and Cesa-Bianchi & Lugosi (2006, *Prediction, Learning, and Games*, Cambridge University Press, `10.1017/CBO9780511546921`). Preserved exact upstream git SHAs untouched. |
| [`docs/OOS_LOCK.md`](../docs/OOS_LOCK.md) | **Unmodified** — verified read-only via `verify_oos_lock(load_config())` returning exact SHA-256 `726b31495c799d44c10b2391e1d8d6b44b0d99d33daacdca0a768fe44c361b54`; zero 2025 metrics appear inside `docs/OOS_LOCK.md`. |

## 2. Documentation & Numeric Consistency Audit

- **Re-verified directly from `data/processed/` parquets** (15 files, `4,941,207` bytes = `4.7123 MB < 10 MB`, `0` NaNs across all parquets):
  - `annual_performance_de.parquet` (`rolling` & `daily_reset` × `realistic` & `ideal`), `dm_matrix_de.parquet`, `q4_15m_uplift_de.parquet` (`100 / 368` daily `rev_60m_nonpositive` rows), `cycling_frontier_de.parquet`, `failure_matrix_de.parquet`, `de_2024_vs_2025.parquet`, `forecasts_de.parquet` (`80%` empirical coverage `6,811 / 8,760 = 77.75%`).
  - **Denominator precision note caught during audit**: Daily `CVaR95` (`realistic`, `rolling`) equals `-142.34` vs `-129.64 EUR/MW/day` (`+12.70`) over the worst `18` days (`floor(0.05 × 365) = 18`, matching `phase_4.md`), and `-138.48` vs `-125.84 EUR/MW/day` (`+12.64`) over the inclusive `<= P05` `19`-day tail (`0.05` quantile). Both denominators are recorded explicitly in `docs/PROJECT_DIGEST.json`.
  - **`lgbm` ranking precision note**: Across `7` forecasting models, `lgbm` ranks `#5/7` on hourly MAE (`13.2450 EUR/MWh`) and `#2/7` on daily Spread MAE (`28.0551`); across `8` non-oracle deterministic dispatch strategies, `#3/8` (`55,650.31 EUR/MW/yr`, `93.12%` capture; `#1/5` single models, `#4/9` non-oracle including `stochastic_ewa`).
  - **`2025-12-03` CVaR80 reconciliation**: `stochastic_ewa` vs `ens_ewa` net cash `+87.08 EUR/MW` (`319.29` vs `232.21`); total value incl. terminal SOC delta `-5.89 EUR/MW` (`226.32` vs `232.21`).
  - **Automated line-anchor check**: All `14` `equation_anchors` verified in-bounds with expected symbol/code matches against live `src/de_bess/` source files (updated `q4_15m_uplift_and_nonpos_guard` to `pipeline.py:262-428` and refreshed screenshot byte sizes: `model_arena.png` `638,237 B` `1440×3267`, `trader_notes.png` `1,027,791 B` `1440×4035` in Final Fix Wave).

## 3. Isolated 5-Package Clean-Venv Deployment Check

- **Environment**: Temporary `/tmp/venv_de_bess_app_check` created with `uv 0.13.8` + `/opt/homebrew/bin/python3.11` (`3.11.17`) and installed strictly via `uv pip install -r requirements.txt` (`326ms`, `35` distributions = `5` root exact pins + transitive web dependencies).
- **Forbidden-package check**: Verified `0` of `{de-bess-arbitrage, de_bess, entsoe-py, pyomo, highspy, lightgbm, mlforecast, scikit-learn, scipy, statsmodels, pyyaml, python-dotenv}` installed. *(Note: `requests==2.34.2` is pulled transitively by `streamlit==1.68.0`, and AST tests confirm `app/` never imports `requests`.)*
- **Cold-start HTTP 200 timing** (`streamlit run app/Home.py --server.headless true --server.port 8519 --server.address 127.0.0.1`):
  - `/_stcore/health`: HTTP `200` in **`0.633s`**
  - `/`: HTTP `200` in **`0.635s`** (target `< 5.0s`)
  - Clean shutdown: `returncode = 0`
- **All 5 pages `AppTest` verification inside clean venv**:

| Page | Render Time | Exceptions | Honesty Banner & Verbatim Footer |
|---|---:|---:|:---:|
| `Home.py` | `8.747s` *(first-import cold cache)* | `0` | PASS |
| `1_Daily_and_Uncertainty_Inspector.py` | `0.097s` | `0` | PASS |
| `2_Model_Arena_and_Failure_Regimes.py` | `0.588s` | `0` | PASS |
| `3_German_Market_Dynamics.py` | `0.111s` | `0` | PASS |
| `4_Traders_Post_Mortem_Notes.py` | `0.169s` | `0` | PASS |

- **Cleanup verified**: Both `/tmp/venv_de_bess_app_check` and `/tmp/check_5pages.py` deleted (`No such file or directory`), and `pgrep -fl "streamlit"` confirmed `0` stray processes.

## 4. Final Hygiene & Verification Gates

- `make check-app-env`: `check-app-env OK: web=['numpy', 'pandas', 'plotly', 'pyarrow', 'streamlit'] (5), pipeline=12 disjoint exact pins`
- `verify_oos_lock(load_config())`: `726b31495c799d44c10b2391e1d8d6b44b0d99d33daacdca0a768fe44c361b54`
- Full `.venv/bin/pytest -v`: **`56 passed in 60.43s (0:01:00)`** (`0` warnings under `filterwarnings = ["error"]`)
- Forbidden tracked-files check (`^(\.env$|references/|data/raw/|study/|\.superpowers/)`): **`0`** *(note: `.env.example` placeholder template is intentionally tracked; real `.env` is strictly untracked/ignored)*
- `git remote -v`: **empty** (zero remotes, zero `gh repo create`, zero `git push`)
- Local home path prefix `git grep`: **`0`** matches in tracked files
- `data/processed/` size: **`4,941,207` bytes (`4.7123 MB < 10 MB`)**, untouched since Phase 4
