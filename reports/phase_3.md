# Phase 3 Report — `Pyomo + HiGHS` Deterministic & CVaR80 Stochastic MILP Engine

> **Status**: PASS — `0` matched-`soc_init` daily dominance violations across `14,600` daily evaluations (`10` strategies × `2` regimes × `2` horizon modes × `365` days); `100%` of MILP solves reached `TerminationCondition.optimal`; `10/10` physics/analytical unit tests green (`0` warnings).

## 1. Optimization Engine Architecture (`src/de_bess/optimization/milp.py`)

- **Solver backend**: Reusable persistent `Pyomo` `ConcreteModel` + `appsi_highs` (`highspy==1.16.1`, `mip_rel_gap = mip_abs_gap = 1e-9`, `output_flag = False`, `log_to_console = False`), cached by `(round(rte, 12), daily_reset)` with mutable `Param`s updated in-place per day.
- **Physical BESS specification** (`config.yaml`): `P_max = 1.0 MW`, `E_nom = 2.0 MWh` (2-hour duration), symmetric charging/discharging efficiency `eta_ch = eta_dis = sqrt(RTE)`, binary exclusivity `u_t in {0, 1}` enforcing `p_ch[t] * p_dis[t] == 0` even under deep negative prices (`-150 EUR/MWh`), `soc[t] in [0, 1]`, and daily cycle cap `sum_t p_dis[t] * dt / E_nom <= max_daily_cycles` (default `1.5` -> annual cap `547.5 EFC`).
- **Friction regimes**:
  - `realistic`: `RTE = 85%`, `c_deg = 20.0 EUR/MWh`, `tie_breaker = 0.0`
  - `ideal`: `RTE = 90%`, `c_deg = 0.0 EUR/MWh`, symmetric `0.5 * tie_breaker * (p_ch + p_dis)` with `tie_breaker = 1e-4 EUR/MWh` (used only inside solver objective, excluded from realized cash settlement)
- **Rolling horizon vs `daily_reset` ablation**:
  - `rolling`: terminal value `+ v_end * E_nom * (soc[T] - soc[0])` using strictly causal `<= D-1` 7-day mean DA price `v_end` (warm-started from late-2024 on `2025-01-01`), carrying real `soc[T]` into day `D+1`'s `soc_init`.
  - `daily_reset`: enforces `soc[0] = soc[T] = 0.5` each day (including causal end-of-day catch-up in `rule_quantile` so `rule_quantile` satisfies identical boundary constraints).
- **20-scenario first-stage locked CVaR80 stochastic MILP (`stochastic_ewa`)**: Rockafellar-Uryasev linearization maximizing `E[R_s] + beta * TailMean_{20%}(R_s) = E[R_s] - beta * CVaR80_shortfall(-R_s)` (`alpha = 0.80`, `beta = 0.50` frozen in `docs/OOS_LOCK.md`) with **one** unified first-stage schedule `(p_ch[t], p_dis[t], u[t], soc[t])` across all 20 causal trailing 60-day `ens_ewa` residual scenarios.
- **Native 15-minute MTU solver**: Dynamic `n_steps = 96` (`dt = 0.25h`) and `n_steps = 100` on the 25-hour `2025-10-26` DST fall-back day.
- **Causal threshold rule baseline (`rule_quantile`)**: Dispatches weekly `naive` signal against trailing 7-day `<= D-1` realized `P20/P80` thresholds (never reads day-`D` realized price).

## 2. Stage 3 Hard-Gate Unit Test Verification (`tests/test_dispatch.py`)

| Gate | Assertion | Result |
|---|---|---:|
| Constant price zero action (`50 EUR/MWh`) | `p_ch = p_dis = 0` under `RTE=0.90`, `0.85`, and `1.0` (`tie_breaker=1e-4`), rolling (`v_end=50`) & `daily_reset` | PASS |
| Analytical 2-price `[20, 120]` profit | Ideal `88.0000 EUR`, realistic `65.0000 EUR`, `daily_reset` `88.0000 EUR` (`|err| < 1e-4`) | PASS |
| Deep negative `-150 EUR/MWh` exclusivity | `p_ch[t] * p_dis[t] <= 1e-9` at every hour under both regimes | PASS |
| Volatile price bounds & cycle cap | `soc in [0, 1]`, `EFC <= cap + 1e-6` for `cap in {1.0, 1.5, 2.0}` | PASS |
| Rolling carry-over vs `daily_reset` | `soc_end(d) == soc_init(d+1)`, `daily_reset` returns `soc_end == 0.5` | PASS |
| CVaR80 identical-scenario limit | Matches deterministic dispatch; obj = `(1 + beta) * R_det` | PASS |
| CVaR80 noisy thin-spread test | Cuts cycling from `> 0.2` EFC (deterministic) to `0.0` EFC | PASS |
| `rule_quantile` causality & `daily_reset` | Zero day-`D` input; `soc_end == 0.5` in `daily_reset`; exclusivity holds | PASS |
| 15m MTU (`96` & `100` DST steps) | Optimal solve, exclusivity, cycle cap, `15m PF > 60m PF` on within-hour spike | PASS |
| Matched-`soc_init` dominance | `0` violations, `dominance_gap_eur >= -1e-4` | PASS |

## 3. 2025 Full-Year 10-Strategy Rolling Results (`365` Days, `8,760` Hours, `1.5` Cycles/Day)

### 3.1 `realistic` Regime (`RTE = 85%`, `c_deg = 20.0 EUR/MWh`)

| Strategy | Net Revenue (EUR/MW/yr) | Gross DA (EUR/MW/yr) | Wear Cost (EUR/MW/yr) | Capture vs PF | EFC | MAE (EUR/MWh) | rMAE | Spread MAE | Pinball Band* | Violations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `perfect_foresight` | 59,763.83 | 75,053.10 | 15,289.27 | 100.00% | 382.23 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0 |
| **`ens_ewa`** | **56,622.71** | 72,233.96 | 15,611.25 | **94.74%** | 390.28 | **11.4218** | **0.4159** | 28.1868 | **3.9211** | 0 |
| `ens_equal` | 56,585.92 | 72,103.68 | 15,517.76 | 94.68% | 387.94 | 11.5249 | 0.4197 | **27.9998** | 5.7625 | 0 |
| `stochastic_ewa` | 56,122.02 | 71,437.73 | 15,315.71 | 93.91% | 382.89 | 11.4218 | 0.4159 | 28.1868 | **3.9211** | 0 |
| `lgbm` | 55,650.31 | 71,399.62 | 15,749.32 | 93.12% | 393.73 | 13.2450 | 0.4823 | 28.0551 | 6.6225 | 0 |
| `lear_vanilla` | 55,459.48 | 70,933.46 | 15,473.98 | 92.80% | 386.85 | 12.2418 | 0.4458 | 29.9894 | 6.1209 | 0 |
| `lear_long` | 55,267.21 | 70,850.58 | 15,583.37 | 92.48% | 389.58 | 12.4816 | 0.4545 | 30.8739 | 6.2408 | 0 |
| `lear_short` | 52,743.73 | 69,112.69 | 16,368.95 | 88.25% | 409.22 | 14.1108 | 0.5138 | 32.4026 | 7.0554 | 0 |
| `naive` | 48,292.64 | 63,829.01 | 15,536.37 | 80.81% | 388.41 | 27.4617 | 1.0000 | 50.1877 | 13.7308 | 0 |
| `rule_quantile` | 23,424.81 | 30,954.22 | 7,529.41 | 39.20% | 188.24 | 27.4617 | 1.0000 | 50.1877 | 13.7308 | 0 |

*\*`ens_ewa` and `stochastic_ewa` report the causal 60-day `[P10, P50, P90]` residual band pinball loss; point-only models report the exact degenerate `[y_hat, y_hat, y_hat]` pinball loss (= `0.5 * MAE`), and `rule_quantile` inherits its weekly `naive` signal error metrics (zero NaNs in `annual_performance_de.parquet`).*

### 3.2 `ideal` Regime (`RTE = 90%`, `c_deg = 0.0 EUR/MWh`, `tie_breaker = 1e-4`)

| Strategy | Net Revenue (EUR/MW/yr) | Capture vs PF | EFC | Violations |
|---|---:|---:|---:|---:|
| `perfect_foresight` | 82,807.57 | 100.00% | 512.59 | 0 |
| **`ens_ewa`** | **79,472.21** | **95.97%** | 518.11 | 0 |
| `ens_equal` | 79,368.14 | 95.85% | 520.91 | 0 |
| `stochastic_ewa` | 78,923.57 | 95.31% | 514.49 | 0 |
| `lgbm` | 78,688.61 | 95.03% | 523.21 | 0 |
| `lear_vanilla` | 78,258.17 | 94.51% | 520.60 | 0 |
| `lear_long` | 78,098.98 | 94.31% | 521.40 | 0 |
| `lear_short` | 75,448.53 | 91.11% | 526.12 | 0 |
| `naive` | 72,384.67 | 87.41% | 512.64 | 0 |
| `rule_quantile` | 33,011.44 | 39.87% | 193.78 | 0 |

### 3.3 `daily_reset` Ablation (`soc[0] = soc[T] = 0.5`)

- Under `realistic` friction, cross-day rolling carry-over raises `perfect_foresight` from `58,159.69` to **`59,763.83 EUR/MW/yr`** (`+1,604.14 EUR`, `+2.76%`) while reducing cycling (`401.06` -> `382.23 EFC`), and raises `ens_ewa` from `54,547.52` to **`56,622.71 EUR/MW/yr`** (`+2,075.19 EUR`, `+3.80%`, `412.36` -> `390.28 EFC`).
- Under `ideal` friction, rolling raises `perfect_foresight` from `81,961.49` to `82,807.57` (`+846.08 EUR`) and `ens_ewa` from `78,377.96` to `79,472.21` (`+1,094.25 EUR`).
- Note: Under `daily_reset`, `lgbm` (`53,479.84`) drops slightly behind `lear_long` (`53,669.49`) and `lear_vanilla` (`53,518.47`), underscoring how cross-day SOC valuation interacts with spread accuracy.

## 4. Dominance & Conservation Audit

- **Daily matched-`soc_init` dominance**: **`0` violations** out of `14,600` daily evaluations (`gap = pf_matched_total_value - strategy_total_value >= -1e-4 EUR`).
- **Annual cumulative check**: Every non-PF strategy stayed strictly below `perfect_foresight` across all `4` `(regime, horizon_mode)` blocks (`rolling/realistic`: `56,622.71 <= 59,763.83`; `rolling/ideal`: `79,472.21 <= 82,807.57`; `daily_reset/realistic`: `54,547.52 <= 58,159.69`; `daily_reset/ideal`: `78,377.96 <= 81,961.49`).
- **Annual EFC cap**: All strategies stayed strictly below `547.5 EFC` (`365 * 1.5`).
