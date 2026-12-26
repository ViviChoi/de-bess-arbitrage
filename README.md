# Germany (`DE-LU`) Day-Ahead BESS Arbitrage: Forecasting Arena & Stochastic CVaR80 MILP Workbench

[![Live App: Streamlit Cloud](https://img.shields.io/badge/Live%20App-Streamlit%20Cloud-FF4B4B?logo=streamlit&logoColor=white)](https://de-bess-arbitrage.streamlit.app)
![License: MIT](https://img.shields.io/badge/license-MIT-blue)
![Python: 3.11](https://img.shields.io/badge/python-3.11-3776AB)
![Market: DE-LU 2023-2025](https://img.shields.io/badge/ENTSO--E-DE--LU%202023--2025-0F4C81)
![Tests: 56/56 Passing](https://img.shields.io/badge/pytest-56%2F56%20passing%20(0%20warnings)-2E8B57)

> **Positioning:** A leak-free, pre-registered **2025 out-of-sample German (`DE-LU`) day-ahead battery arbitrage research workbench** pairing a clean-room MIT LEAR + `MLForecast`/`LightGBM` + Online EWA forecasting arena with a persistent `Pyomo + HiGHS` deterministic and 20-scenario Rockafellar-Uryasev CVaR80 MILP optimizer — built to quant-desk auditing standards for European BESS optimizers and power trading teams (Enspired, Entrix, Suena, Statkraft, RWE, Axpo, Modo Energy).

> [!NOTE]
> **Live Interactive Cockpit:** [https://de-bess-arbitrage.streamlit.app](https://de-bess-arbitrage.streamlit.app) (hosted on Streamlit Community Cloud, Python 3.11, strictly 5 exact-pinned web packages). All metrics, figures, and screenshots below are generated directly from verified artifacts in `data/processed/` (`4,941,207` bytes = `4.712 MB`, `0` NaNs) under frozen 2024 OOS lock `726b31495c799d44c10b2391e1d8d6b44b0d99d33daacdca0a768fe44c361b54`.

---

## Key Headline Takeaways (`1 MW / 2 MWh`, `DE-LU` Full-Year 2025 OOS)

- **Realizable Realistic Arbitrage (`RTE = 85%`, `c_deg = 20 EUR/MWh`, `1.5 cycles/day`):** Online EWA (`ens_ewa`) captured **`56,622.71 EUR/MW/yr`** (**`94.74%`** of Perfect Foresight's `59,763.83 EUR/MW/yr` at `390.28 EFC`), with **`0 / 14,600`** matched-`soc_init` daily dominance violations.
- **Unvarnished Honest Verdicts:** Out of 5 pre-registered hypotheses locked strictly on `2023–2024` data before inspecting `2025`, **2 passed (`H4a`, `H4b`), 2 were mixed (`H1`, `H2`), and 1 failed (`H3`)** — zero post-hoc retuning.
- **Point MAE ≠ Economic Capture Rate:** `lgbm` ranked **`#5/7`** on hourly MAE (`13.2450 EUR/MWh`) yet **`#2/7`** on daily Spread MAE (`28.0551 EUR/MWh`) and **`#3/8`** among non-oracle deterministic strategies on net revenue (`55,650.31 EUR/MW/yr`, `93.12%` capture; `#1/5` single models, `#4/9` non-oracle including `stochastic_ewa`).
- **Q4 2025 SDAC 15-Min MTU Cutover (`2025-10-01`):** Switching from 60-minute to native 15-minute day-ahead prices lifted realistic Q4 profit by **`+25.54%`** (`9,622.53` vs `7,664.66 EUR/MW`) for Perfect Foresight upper bound and **`+24.93%`** (`4,681.07` vs `3,746.83 EUR/MW`) for strictly causal `D-1` persistence lower bound — robust after excluding the 25-hour `2025-10-26` DST day (`+25.43%` / `+25.16%`).
- **Structural German Shift (`2024 → 2025`):** Negative-price hours jumped **`457 → 576`** (`+26.04%`), EEG §51 `>= 4h` consecutive negative blocks rose **`57 → 79`** (`+38.60%`), and Perfect Foresight realistic arbitrage rose **`49,900.89 → 59,763.83 EUR/MW/yr`** (`+19.77%`).

---

## Interactive 5-Page Cockpit Tour (Real-Chrome Full-Page Captures)

The web app runs on a **strictly isolated 5-package runtime** (`numpy`, `pandas`, `plotly`, `pyarrow`, `streamlit` — zero `entsoe-py`, `pyomo`, `highspy`, `lightgbm`, or `mlforecast` imports).

| 1. DE-LU Executive Cockpit (`app/Home.py`) | 2. Daily & Uncertainty Inspector |
|:---:|:---:|
| ![DE-LU Executive Cockpit](docs/screenshots/home.png) | ![Daily and Uncertainty Inspector](docs/screenshots/daily_uncertainty.png) |
| Regime toggle, exact `float64` cycling frontier selectors, H1–H4 scorecard, governance strip & DA-only vs indicative multi-market stack | Synchronized 3-row hourly plot: realized DA + `ens_ewa` + `[P10, P90]`, dispatch/SOC%, and Solar/Wind/Load fundamentals |

| 3. Model Arena & Failure Regimes | 4. German Market Dynamics |
|:---:|:---:|
| ![Model Arena and Failure Regimes](docs/screenshots/model_arena.png) | ![German Market Dynamics](docs/screenshots/german_dynamics.png) |
| MAE vs Capture decoupling, one-sided DM matrix, monthly & weather-regime failure heatmaps, 365d Online EWA weights & confidence dip | 2024 vs 2025 EEG §51 shift, Q4 2025 15m vs 60m uplift (92d & 91d non-DST), and `12`-cell `c_deg × max_daily_cycles` frontier |

### 5. Trader's Post-Mortem Notes

![Trader's Post-Mortem Notes](docs/screenshots/trader_notes.png)

*Top 3 best realized sessions and top 3 worst matched-SOC shortfall days, including explicit `2025-12-03` CVaR80 cash vs terminal SOC reconciliation (`+87.08 EUR/MW` cash net; `-5.89 EUR/MW` total value incl. terminal SOC delta) and `2025-11-26` year-low causal confidence flag (`31.31/100`, `expert_std = 55.85 EUR/MWh`).*

---

## Pre-Registered Hypotheses & Honest 2025 OOS Verdicts

All hyperparameters were calibrated strictly on `2023–2024` (`17,544` hourly rows) and locked in [`docs/OOS_LOCK.md`](docs/OOS_LOCK.md) (`SHA-256: 726b31495c799d44c10b2391e1d8d6b44b0d99d33daacdca0a768fe44c361b54`) before evaluating `2025` (`365` days / `8,760` hours).

| ID | Hypothesis (Realistic `RTE=85%, c_deg=20` unless noted) | Verdict | Primary vs Benchmark (Exact Denominator) | Evidence & Nuance |
|---|---|:---:|---|---|
| **H1** | Split German physical fundamentals (`lear_long`, `lgbm`, `ens_ewa`) beat both `naive` and merged `lear_vanilla` on capture rate | **MIXED** | `ens_ewa` `94.74%`, `lgbm` `93.12%`, `lear_long` `92.48%` vs `lear_vanilla` `92.80%`, `naive` `80.81%` (vs `PF = 59,763.83 EUR/MW/yr`) | **2/3** split-physical models beat both baselines. Linear `lear_long` trailed `lear_vanilla` by `-0.32 pp` (`norm=1` DM `p=0.0260`, `norm=2` `p=0.4439`). |
| **H2** | Forecast combination paradox: `lgbm` & `ens_ewa` beat `lear_short`, `lear_long`, and `ens_equal` on net revenue | **MIXED** | `ens_ewa` `56,623`, `lgbm` `55,650` vs `ens_equal` `56,586`, `lear_long` `55,267`, `lear_short` `52,744 EUR/MW/yr` | `ens_ewa` beat all linear models and edged `ens_equal` (`+37 EUR`, `norm=1` DM `p=0.0018`). `lgbm` beat both LEAR experts (`+383` / `+2,907 EUR`) but trailed `ens_equal` (`-936 EUR`). |
| **H3** | 20-scenario CVaR80 stochastic MILP raises net revenue or cuts EFC by `>= 5%` vs deterministic `ens_ewa` | **FAIL** | `56,122.02 EUR/MW/yr` (`382.89 EFC`) vs `56,622.71 EUR/MW/yr` (`390.28 EFC`) | `Δ = -500.70 EUR (-0.88%)`, `ΔEFC = -7.39 (-1.89%)`. Failed the pre-registered revenue/cycle bar, though it delivered **tail-risk insurance**: `P05` `-66.32 → -56.32 EUR/day`, `CVaR95` (worst `18` days, `floor(0.05×365)`) `-142.34 → -129.64 EUR/day`, `EUR/EFC` `145.08 → 146.57`, negative-profit days `46 → 44`. |
| **H4a** | Q4 2025 SDAC 15-min MTU uplift exceeds `+5%` vs hourly 60-min settlement (`92` days) | **PASS** | PF `9,622.53` vs `7,664.66 EUR/MW` (**`+25.54%`**); `D-1` persistence `4,681.07` vs `3,746.83 EUR/MW` (**`+24.93%`**) | Both upper bound (PF) and strictly causal lower bound (`D-1` persistence) cleared `+5%` by ~`5×`. Non-DST 91-day check: **`+25.43%`** (PF) / **`+25.16%`** (`D-1` persistence). |
| **H4b** | Raising daily cycle cap `1.0 → 1.5 → 2.0` at `c_deg = 20 EUR/MWh` strictly increases realized net revenue | **PASS** | PF `54,298 / 59,764 / 61,220`; `ens_ewa` `51,764 / 56,623 / 57,834 EUR/MW/yr` | Strictly increasing with diminishing returns (`+4,859 EUR` from `1.0→1.5`, `+1,211 EUR` from `1.5→2.0`; total **`+6,070.17 EUR/MW/yr`** for `ens_ewa`). |

---

## Full 2025 10-Strategy Results (`rolling`, `1.5 cycles/day`, `365` Days)

### Realistic (`RTE = 85%`, `c_deg = 20.0 EUR/MWh`) vs Ideal (`RTE = 90%`, `c_deg = 0.0 EUR/MWh`)

| Strategy | Realistic Net (EUR/MW/yr) | Capture % | EFC | Ideal Net (EUR/MW/yr) | Ideal Capture % | Ideal EFC | MAE (EUR/MWh) | rMAE | Spread MAE | Pinball Band* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `perfect_foresight` *(oracle)* | 59,763.83 | 100.00% | 382.23 | 82,807.57 | 100.00% | 512.59 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| **`ens_ewa`** | **56,622.71** | **94.74%** | 390.28 | **79,472.21** | **95.97%** | 518.11 | **11.4218** | **0.4159** | 28.1868 | **3.9211** |
| `ens_equal` | 56,585.92 | 94.68% | 387.94 | 79,368.14 | 95.85% | 520.91 | 11.5249 | 0.4197 | **27.9998** | 5.7625 |
| `stochastic_ewa` *(CVaR80)* | 56,122.02 | 93.91% | 382.89 | 78,923.57 | 95.31% | 514.49 | 11.4218 | 0.4159 | 28.1868 | **3.9211** |
| **`lgbm`** | **55,650.31** | **93.12%** | 393.73 | 78,688.61 | 95.03% | 523.21 | **13.2450** | 0.4823 | **28.0551** | 6.6225 |
| `lear_vanilla` *(merged 2-exog)* | 55,459.48 | 92.80% | 386.85 | 78,258.17 | 94.51% | 520.60 | 12.2418 | 0.4458 | 29.9894 | 6.1209 |
| `lear_long` *(split 721d)* | 55,267.21 | 92.48% | 389.58 | 78,098.98 | 94.31% | 521.40 | 12.4816 | 0.4545 | 30.8739 | 6.2408 |
| `lear_short` *(split 84d)* | 52,743.73 | 88.25% | 409.22 | 75,448.53 | 91.11% | 526.12 | 14.1108 | 0.5138 | 32.4026 | 7.0554 |
| `naive` *(Tue–Fri D-1 / Sat–Mon D-7)* | 48,292.64 | 80.81% | 388.41 | 72,384.67 | 87.41% | 512.64 | 27.4617 | 1.0000 | 50.1877 | 13.7308 |
| `rule_quantile` *(causal P20/P80)* | 23,424.81 | 39.20% | 188.24 | 33,011.44 | 39.87% | 193.78 | 27.4617 | 1.0000 | 50.1877 | 13.7308 |

*\*`ens_ewa` and `stochastic_ewa` report mean pinball loss of the causal 60-day `[P10, P50, P90]` residual band (empirical 80% coverage: `77.75%` = `6,811 / 8,760` hours). Point-only forecasts report degenerate `[ŷ, ŷ, ŷ]` pinball loss (`0.5 × MAE`); `rule_quantile` inherits its weekly `naive` signal error metrics. All 10 strategies had `0` daily matched-SOC dominance violations.*

> **MAE vs Capture Rate Decoupling:** Arbitrage pays on **peak/trough ordering and intraday spread**, not uniform level MAE. On `67` `Winter Dunkelflaute Spike` days, `lgbm` led **every model** (`91.92%` realistic capture vs `90.06%` `lear_vanilla`, `89.01%` `lear_long`, `88.19%` `ens_ewa`), lifting `lgbm` from **`#5/7` hourly MAE** (`13.2450`) to **`#3/8` deterministic non-oracle net revenue** (`#4/9` non-oracle incl. `stochastic_ewa`, `#1/5` single models). Meanwhile, `ens_ewa` dominated the `206` `Normal Low-Vol` days (`94.63%` vs `91.23%` `lgbm`).

### Cross-Day Rolling vs `daily_reset` Ablation (`soc[0] = soc[T] = 0.5`)

| Regime | Strategy | `daily_reset` Net (EUR/MW/yr) | `rolling` Net (EUR/MW/yr) | Rolling Gain | EFC (`daily_reset → rolling`) |
|---|---|---:|---:|---:|---:|
| `realistic` | `perfect_foresight` | 58,159.69 | **59,763.83** | +1,604.14 (+2.76%) | 401.06 → **382.23** |
| `realistic` | `ens_ewa` | 54,547.52 | **56,622.71** | +2,075.19 (+3.80%) | 412.36 → **390.28** |
| `ideal` | `perfect_foresight` | 81,961.49 | **82,807.57** | +846.08 (+1.03%) | 531.68 → **512.59** |
| `ideal` | `ens_ewa` | 78,377.96 | **79,472.21** | +1,094.25 (+1.40%) | 536.89 → **518.11** |

*Notable inversion under `daily_reset` (`realistic`):* `lgbm` (`53,479.84`) drops slightly behind `lear_long` (`53,669.49`) and `lear_vanilla` (`53,518.47`), confirming that cross-day SOC carry-over valuation interacts directly with spread accuracy.

---

## German Structural Shift (`2024 → 2025`) & Q4 2025 SDAC 15-Minute Uplift

### Annual `DE-LU` Structural Evolution (`ENTSO-E` + EEG §51 Audit)

| Metric (`DE_LU`) | 2024 (`366d`, `8,784h`) | 2025 (`365d`, `8,760h`) | YoY Change |
|---|---:|---:|---:|
| Mean DA price (EUR/MWh) | 78.51 | 89.32 | +10.81 (+13.77%) |
| Mean daily min–max spread (EUR/MWh) | 111.20 | 124.13 | +12.93 (+11.63%) |
| Negative-price hours (`< 0 EUR/MWh`) | 457 (5.20%) | **576 (6.58%)** | **+119 (+26.04%)** |
| EEG §51 `>= 4h` consecutive negative blocks | 57 (56 days) | **79 (78 days)** | **+22 (+38.60%)** |
| PF `realistic` net revenue (EUR/MW/yr) | 49,900.89 | **59,763.83** | **+9,862.94 (+19.77%)** |
| PF `ideal` net revenue (EUR/MW/yr) | 72,936.14 | **82,807.57** | **+9,871.42 (+13.53%)** |

*Zero-or-negative hours rose `519 → 654`; `>= 1h` negative blocks rose `90 → 104`. Peak negative-price months shifted earlier into May–June in 2025 (`2025-06`: `141h`, `2025-05`: `129h`).*

### Q4 2025 Native `15-min` vs `60-min` MTU Uplift (`2025-10-01` .. `2025-12-31`)

| Strategy | Regime | 92d `15m` (EUR/MW) | 92d `60m` (EUR/MW) | 92d Uplift | 91d Non-DST Uplift | `2025-10-26` DST (`100q` vs `24h`) |
|---|---|---:|---:|---:|---:|---:|
| `perfect_foresight` *(upper bound)* | `realistic` | **9,622.53** | 7,664.66 | +1,957.88 (**+25.54%**) | +1,943.29 (**+25.43%**) | 38.79 vs 24.21 (+14.59 EUR) |
| `d1_persistence` *(causal lower bound)* | `realistic` | **4,681.07** | 3,746.83 | +934.24 (**+24.93%**) | +936.90 (**+25.16%**) | 20.00 vs 22.67 (-2.67 EUR) |
| `perfect_foresight` *(upper bound)* | `ideal` | **15,520.55** | 13,046.96 | +2,473.59 (**+18.96%**) | +2,455.17 (**+18.92%**) | 88.68 vs 70.26 (+18.42 EUR) |
| `d1_persistence` *(causal lower bound)* | `ideal` | **10,560.23** | 9,497.53 | +1,062.70 (**+11.19%**) | +1,070.04 (**+11.35%**) | 60.77 vs 68.10 (-7.33 EUR) |

*DST & denominator audit:* On `2025-10-26` (Central European fall-back), raw 15-minute data has `100` quarters (`25h`) while the standardized 24-hour panel averages the repeated `02:00` hour (`24h`). Removing that day shifts Q4 uplift by only `±0.04` to `±0.23 pp`. At the daily grain, `100 / 368` rows have `rev_60m_eur_mw <= 1e-6` (`rev_60m_nonpositive = True`, percentage suppressed to `0.0%` to avoid sign-inversion ratios). Note also that December 2025 `d1_persistence` (`realistic`) returned **`-7.22%`** (`81.55` vs `87.89 EUR/MW`), showing blind quarter-hour persistence loses value when winter intra-hour spikes shift timing.

---

## Mathematical Formulation

Exact code anchors for every equation below are machine-verified in [`docs/PROJECT_DIGEST.json`](docs/PROJECT_DIGEST.json) (`equation_anchors`).

### 1. Clean-Room MIT LEAR (`AsinhMedianScaler` + `LassoLarsIC`)

For each target day `d` and hour `h ∈ {0, …, 23}`, training uses strictly prior rows (`≤ d-1`) scaled with median and normal-consistent MAD (`c = 1.482602218505602`, falling back to `std`, then `1.0` when `MAD = 0`):

$$
z_{t,j} = \operatorname{arsinh}\!\left(\frac{x_{t,j} - \operatorname{med}_j}{s_j}\right), \qquad
s_j = \begin{cases} c \cdot \operatorname{median}\!\left(|x_{\cdot,j} - \operatorname{med}_j|\right), & \text{if } > \varepsilon \\ \operatorname{std}(x_{\cdot,j}), & \text{elif } > \varepsilon \\ 1, & \text{otherwise} \end{cases}
$$

Each hour solves a sparse linear regression over 24h price lags (`d-1, d-2, d-3, d-7`), 24h exogenous DA forecasts (`d-1, d-7, d`), and 7 unscaled weekday indicators via `LassoLarsIC(criterion="aic")` when `n > p_{\text{active}} + 1` (`lear_long`, `lear_vanilla`), or leak-free causal `TimeSeriesSplit` `lasso_path` CV when `p_{\text{active}} + 1 ≥ n` (`lear_short`, `84d`):

$$
\hat{\beta}_{0,h},\,\hat{\beta}_h = \arg\min_{\beta_{0,h},\,\beta_h}\; \frac{1}{2n}\left\|\tilde{y}_h - \beta_{0,h}\mathbf{1} - Z_{\text{active}}\beta_h\right\|_2^2 + \alpha_h \|\beta_h\|_1, \qquad
\hat{y}_{d,h} = s_{y,h}\,\sinh\!\left(\operatorname{clip}(\hat{\tilde{y}}_{d,h}, -20, 20)\right) + \operatorname{med}_{y,h}
$$

### 2. Causal Online EWA Forecaster (`window = 30d`, `η = 0.2`, `shrinkage = 0.15`)

Combining heterogeneous experts $\mathcal{E} = \{\text{lear\_short}, \text{lear\_long}, \text{lgbm}\}$ strictly from trailing daily MAE $\bar{\ell}_{d,m} = \frac{1}{|\mathcal{W}_d|}\sum_{\tau \in \mathcal{W}_d} \text{MAE}_{\tau,m}$ with $\mathcal{W}_d \subset \{\tau < d\}$ (`|\mathcal{W}_d| ≤ 30`):

$$
p_{d,m} = \frac{\exp\!\left(-\eta\left(\bar{\ell}_{d,m} - \min_{j \in \mathcal{E}} \bar{\ell}_{d,j}\right)\right)}{\sum_{j \in \mathcal{E}} \exp\!\left(-\eta\left(\bar{\ell}_{d,j} - \min_{r \in \mathcal{E}} \bar{\ell}_{d,r}\right)\right)}, \qquad
w_{d,m} = (1 - \lambda)\,p_{d,m} + \lambda\,\frac{1}{|\mathcal{E}|}, \qquad
\hat{y}^{\text{EWA}}_{d,h} = \sum_{m \in \mathcal{E}} w_{d,m}\,\hat{y}_{d,h,m}
$$

where $\eta = 0.2$ and $\lambda = 0.15$ were frozen on `2024` (keeping all expert weights in `[17.8%, 48.0%]` across `2025` with zero collapse).

### 3. Rolling-Horizon Deterministic BESS MILP (`Pyomo + AppsiHighs`)

For `1 MW / 2 MWh` (`P_max = 1.0`, `E_nom = 2.0`), symmetric efficiency $\eta = \sqrt{\text{RTE}}$, binary exclusivity $u_t \in \{0, 1\}$, daily cycle limit $C_{\max} \in \{1.0, 1.5, 2.0\}$, causal `≤ d-1` 7-day mean terminal price $v_{\text{end}}$, and `Δt ∈ {1.0, 0.25} h`:

$$
\max_{\{p^{\text{ch}}_t, p^{\text{dis}}_t, u_t, \text{SoC}_t\}}\;
\sum_{t=0}^{T-1}\left[\hat{\pi}_t\,(p^{\text{dis}}_t - p^{\text{ch}}_t) - c_{\text{deg}}\,p^{\text{dis}}_t - \frac{\tau_{\text{tb}}}{2}(p^{\text{ch}}_t + p^{\text{dis}}_t)\right]\Delta t
+ v_{\text{end}}\,E_{\text{nom}}\,(\text{SoC}_T - \text{SoC}_0)
$$

$$
\text{s.t.}\quad
\text{SoC}_{t+1} = \text{SoC}_t + \frac{\eta\,p^{\text{ch}}_t - p^{\text{dis}}_t/\eta}{E_{\text{nom}}}\,\Delta t, \quad
0 \le p^{\text{ch}}_t \le P_{\max} u_t, \quad
0 \le p^{\text{dis}}_t \le P_{\max}(1 - u_t), \quad
\text{SoC}_t \in [0, 1], \quad
\sum_{t=0}^{T-1} \frac{p^{\text{dis}}_t \Delta t}{E_{\text{nom}}} \le C_{\max}
$$

In `rolling` mode, realized $\text{SoC}_T$ carries directly into day `d+1`; in `daily_reset` mode, $\text{SoC}_0 = \text{SoC}_T = 0.5$ and $v_{\text{end}} = 0$.

### 4. 20-Scenario First-Stage Locked Rockafellar-Uryasev CVaR80 (`α = 0.80`, `β = 0.50`)

Using $K = 20$ SHA-256 day-seeded complete 24h residual vectors drawn strictly from `≤ d-1` trailing 60 days, one unified physical schedule $(p^{\text{ch}}, p^{\text{dis}}, u, \text{SoC})$ is locked across all scenarios before realization:

$$
\max_{p^{\text{ch}},\,p^{\text{dis}},\,u,\,\text{SoC},\,\zeta,\,z \ge 0}\;
\frac{1}{K}\sum_{k=1}^{K} R_k + \beta\left(\zeta - \frac{1}{(1-\alpha)K}\sum_{k=1}^{K} z_k\right)
\qquad\text{s.t.}\quad z_k \ge \zeta - R_k \;\;\forall k \in \{1,\dots,K\}
$$

where $R_k$ evaluates the exact physical dispatch schedule on scenario price trajectory $\pi^{(k)}$ plus terminal value $v_{\text{end}} E_{\text{nom}}(\text{SoC}_T - \text{SoC}_0)$. Equivalently, this maximizes $\mathbb{E}[R] - \beta\,\operatorname{CVaR}_{0.80}(-R)$.

---

## Honest German Market Boundaries & Limitations

1. **Pure DA-Only vs Full Commercial Stack:** Realized `ens_ewa` net profit (`56.6k EUR/MW/yr` after `15.6k` wear) covers **Day-Ahead spot arbitrage only**. Public industry commentary (e.g., Modo Energy, Enspired, `regelleistung.net`) places actively co-optimized German 2h BESS portfolios combining `DA + IDC/IDA1–3 + FCR/aFRR` capacity and energy roughly in the **`~100k–250k EUR/MW/yr` gross** indicative band (varies strongly by year, pre-qualification, and reserve clearing — *not* directly comparable to net-of-wear DA-only arbitrage). Network fees, EEG/grid levies, taxes, and bid-ask slippage are excluded.
2. **Fixed Price-Taker Volume vs EPEX Step/Block Limit Orders:** This model optimizes a fixed `1 MW / 2 MWh` schedule as a zero-impact price-taker against clearing prices. Real EPEX SPOT bidding uses price-quantity step curves, linked block orders, and order-book depth; forecast errors near flat spreads create execution slippage absent from single-price settlement.
3. **Fleet Cannibalization & Market Reflexivity:** Historical 2023–2025 `DE_LU` prices do not internalize future multi-GW German standalone BESS buildout. As storage capacity scales relative to peak/trough depth, marginal arbitrage spreads will compress endogenously.
4. **Statistical & Modeling Caveats:**
   - **LightGBM 2024 grid edge:** Locked Candidate 3 selected `num_leaves = 63`, sitting at the upper edge of the 6-candidate 2024 grid (`{15, 31, 63}`); intentionally left untuned after freezing `docs/OOS_LOCK.md`.
   - **Borderline DM autocorrelation caveat:** Pairwise multivariate DM tests follow Lago et al. (2021) unadjusted daily loss variance (`ddof=0`). Strongly separated pairs (`ens_ewa` vs `naive` `p = 5.9e-58`, vs `lear_long` `p = 3.0e-09`) are unaffected, whereas the borderline `norm=1` `lear_vanilla` vs `lear_long` result (`p = 0.0260`, `norm=2` `p = 0.4439`) would benefit from a Newey-West / HAC variance check.
   - **`v_end` & DST boundary:** Rolling `v_end` uses raw `≤ d-1` 7-day mean DA price (unadjusted by `η_dis`) uniformly across all strategies and matched-SOC PF ceilings. Q4 `2025-10-26` compares `100` native quarters (`25h`) against `24h` averaged hourly prices (`±0.04–0.23 pp` effect).
   - **`sMAPE` distortion:** Negative/near-zero hours inflate `ens_ewa` `sMAPE` (`28.04%` overall, `139.49%` on negative hours, `161.26%` for `|price| < 10`, vs `11.54%` for `price >= 20 EUR/MWh`); economic capture rate, MAE, RMSE, rMAE, Spread MAE, and Pinball are the primary metrics.

---

## Quickstart (`5` Commands)

**Option A — Launch the 5-Page Cockpit (5 Web Packages Only, Precomputed Data Included)**

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/streamlit run app/Home.py --server.headless true
```

**Option B — Reproduce Full Offline Pipeline & Test Suite (Requires Free ENTSO-E Web API Token)**

```bash
uv venv --python 3.11 .venv && make install && cp .env.example .env   # edit .env to add ENTSOE_API_KEY
make all && make test
```

*(Other useful targets: `make check-app-env`, `make smoke`, `make probe`.)*

---

## Repository Structure

```text
01_DE_bess_arbitrage/
├── app/                                # Isolated 5-pkg Streamlit + Plotly cockpit
│   ├── Home.py                         # Executive cockpit & H1–H4 scorecard
│   ├── utils.py                        # Cached loaders, XSS/Plotly escaping & palette
│   └── pages/                          # Daily Inspector, Model Arena, DE Dynamics, Post-Mortems
├── config/benchmarks_de.yaml           # Indicative German multi-market context
├── config.yaml                         # Single source of truth + frozen OOS lock SHA-256
├── data/processed/                     # 13 zstd Parquets + 2 JSONs (15 files, 4.712 MB, 0 NaNs)
├── docs/
│   ├── DEVIATIONS.md                   # ADR-001 through ADR-008
│   ├── OOS_LOCK.md                     # Frozen 2024 calibration grids (zero 2025 leakage)
│   ├── PROJECT_DIGEST.json             # Machine-readable KPIs, anchors & artifact inventory
│   ├── REFERENCES.md                   # Read-only reference SHAs & literature DOIs
│   └── screenshots/                    # 5 full-page 1440px real-Chrome QA PNGs
├── reports/phase_{0..6}.md             # Audited phase-by-phase engineering logs
├── requirements.txt                    # Strictly 5 exact-pinned web runtime packages
├── requirements-pipeline.txt           # 12 disjoint exact-pinned offline pipeline packages
├── src/de_bess/
│   ├── config.py                       # Repo containment & canonical OOS lock hash guard
│   ├── data/                           # ENTSO-E batched client, DST/gap cleaning & EEG §51
│   ├── models/                         # Clean-room MIT LEAR, MLForecast+LightGBM, Online EWA
│   ├── optimization/milp.py            # Persistent AppsiHighs deterministic & CVaR80 MILP
│   ├── pipeline.py                     # End-to-end 2025 OOS, Q4 15m, frontier & KPI writer
│   └── smoke_check.py                  # Toolchain & Zenodo DE.csv verification harness
└── tests/                              # 56 pytest checks (0 warnings under error mode)
```

---

## License & Attribution

- **Authors:** [Jiawen (@JW2000Cc)](https://github.com/JW2000Cc) & [ViviChoi (@ViviChoi)](https://github.com/ViviChoi)
- **Companion Germany Grid Project (Track 2):** [de-grid-netzbooster](https://github.com/ViviChoi/de-grid-netzbooster) ([Live App](https://de-grid-netzbooster.streamlit.app)) — German EHV Congestion, Redispatch 2.0 & 250 MW Netzbooster Workbench
- **License:** [MIT License](LICENSE) (Copyright © 2026 Jiawen and ViviChoi).
- **Clean-Room Attribution:** `src/de_bess/models/lear.py` is a **100% clean-room MIT implementation** using `numpy`, `pandas`, and `scikit-learn`. `jeslago/epftoolbox` (whose individual source files carry `AGPL-3.0` headers despite an `Apache-2.0` root `LICENSE`) was inspected read-only in a gitignored directory solely to verify lag indexing, scaling math, and DM test conventions — **zero source code was copied** (see ADR-001 in [`docs/DEVIATIONS.md`](docs/DEVIATIONS.md)).
- **Key References** (full list + exact commit SHAs in [`docs/REFERENCES.md`](docs/REFERENCES.md)):
  - Lago, J., Marcjasz, G., De Schutter, B., & Weron, R. (2021). *Applied Energy*, 293, 116983. `https://doi.org/10.1016/j.apenergy.2021.116983`
  - Rockafellar, R. T., & Uryasev, S. (2000). *The Journal of Risk*, 2(3), 21–41. `https://doi.org/10.21314/JOR.2000.038`
  - Cesa-Bianchi, N., & Lugosi, G. (2006). *Prediction, Learning, and Games.* Cambridge University Press. `https://doi.org/10.1017/CBO9780511546921`
  - Data: [ENTSO-E Transparency Platform (`DE-LU`)](https://transparency.entsoe.eu/) & [Zenodo `4624805` (`DE.csv`)](https://zenodo.org/records/4624805/files/DE.csv).

*Data: ENTSO-E Transparency Platform (DE-LU). Built with Pyomo, HiGHS, MLForecast & Plotly. MIT License*
