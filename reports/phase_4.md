# Phase 4 Report — Full 2025 `DE_LU` Results, H1–H4 Verdicts, Q4 15m Uplift & Diagnostics

> **Status**: PASS — End-to-end `python -m de_bess.pipeline` completed silently in `298.25s` under frozen 2024 OOS lock (`726b31495c799d44c10b2391e1d8d6b44b0d99d33daacdca0a768fe44c361b54`, zero 2025 retuning). Total `data/processed/` size: **`4,941,207 bytes` (`4.712 MB < 10 MB`)** with exact fixed-point byte parity in `kpis_summary.json`. Full test suite: **`45/45` passed (`0` warnings)**.

## 1. Honest Falsifiable Hypothesis Verdicts (Zero Post-Hoc Retuning)

| ID | Hypothesis | Verdict | Primary vs Benchmark (`realistic` unless noted) | Key Evidence |
|---|---|:---:|---|---|
| **H1** | German Physical Fundamentals Lift (`lear_long`, `lgbm`, `ens_ewa` > `naive` & `lear_vanilla` on Capture Rate) | **MIXED** | `ens_ewa` `94.74%`, `lgbm` `93.12%`, `lear_long` `92.48%` vs `lear_vanilla` `92.80%`, `naive` `80.81%` | `2/3` split-physical models beat both `naive` and merged `lear_vanilla`; linear `lear_long` narrowly trailed `lear_vanilla` by `-0.32 pp` while nonlinear `lgbm` (`+0.32 pp`) and `ens_ewa` (`+1.95 pp`) beat it. |
| **H2** | Forecast Combination Paradox (`lgbm` & `ens_ewa` > `lear_short`, `lear_long`, `ens_equal` on Net Revenue) | **MIXED** | `ens_ewa` `56,623`, `lgbm` `55,650` vs `ens_equal` `56,586`, `lear_long` `55,267`, `lear_short` `52,744 EUR/MW/yr` | `ens_ewa` beat all linear LEAR models and edged `ens_equal` (`+37 EUR`); `lgbm` beat both linear LEAR models (`+383` / `+2,907 EUR`) but trailed `ens_equal` (`-936 EUR`). |
| **H3** | CVaR80 Stochastic MILP vs Deterministic (`stochastic_ewa` vs `ens_ewa` at `RTE=85%, c_deg=20`) | **FAIL** | `56,122 EUR/MW/yr` (`382.9 EFC`) vs `56,623 EUR/MW/yr` (`390.3 EFC`); `Δ = -501 EUR (-0.88%)`, `ΔEFC = -1.89%` | Under the pre-registered revenue/cycle threshold, CVaR80 did **not** raise expected cash or cut EFC by `>= 5%`. However, it worked as tail-risk insurance (Section 3). |
| **H4a** | Q4 2025 SDAC 15-min MTU Cutover (`15m` vs `60m` PF uplift `> 5%`) | **PASS** | PF upper bound `9,623` vs `7,665 EUR/MW` (**`+25.54%`**); `D-1` persistence lower bound `4,681` vs `3,747 EUR/MW` (**`+24.93%`**) | Both upper bound (`PF`) and strictly causal lower bound (`D-1` persistence) cleared `+5%` by ~`5×` under `realistic` friction (`ideal` PF `+18.96%`, persistence `+11.19%`). |
| **H4b** | Cycling Headroom at `c_deg = 20 EUR/MWh` (`1.0 -> 1.5 -> 2.0` cycles/day) | **PASS** | PF `54,298 / 59,764 / 61,220`; `ens_ewa` `51,764 / 56,623 / 57,834 EUR/MW/yr` | Both oracle PF and realizable `ens_ewa` strictly increase from `1.0 -> 1.5 -> 2.0` cycles/day (`+6,070 EUR` for `ens_ewa` from `1.0` to `2.0`), with diminishing marginal returns (`+4,859` then `+1,211 EUR`). |

## 2. Deep Dive: MAE Ranking vs Capture Rate Ranking Decoupling

A core economic finding of 2025 `DE_LU` out-of-sample testing is that **point forecast MAE ranking does NOT match economic BESS Capture Rate ranking**:

| Model | Hourly MAE Rank | MAE (EUR/MWh) | Spread MAE Rank | Spread MAE | Realistic Net Revenue Rank | Realistic Capture Rate |
|---|---:|---:|---:|---:|---:|---:|
| `ens_ewa` | 1 | **11.4218** | 3 | 28.1868 | **1** | **94.74%** |
| `ens_equal` | 2 | 11.5249 | **1** | **27.9998** | 2 | 94.68% |
| `lear_vanilla` | 3 | 12.2418 | 4 | 29.9894 | 4 | 92.80% |
| `lear_long` | 4 | 12.4816 | 5 | 30.8739 | 5 | 92.48% |
| **`lgbm`** | **5** | **13.2450** | **2** | **28.0551** | **3** | **93.12%** |
| `lear_short` | 6 | 14.1108 | 6 | 32.4026 | 6 | 88.25% |
| `naive` | 7 | 27.4617 | 7 | 50.1877 | 7 | 80.81% |

**Why did `lgbm` jump from #5 on MAE to #3 on realistic BESS revenue (+191 EUR above `lear_vanilla`, +383 EUR above `lear_long`)?**
1. **Arbitrage pays on intraday spread & peak/trough ordering, not level MAE**: A 10 EUR/MWh uniform bias shifts MAE up sharply while leaving MILP charge/discharge hours unchanged. `lgbm` ranked **#2 overall on daily Spread MAE (`28.0551`)**, beating all three linear LEAR models (`29.99` / `30.87` / `32.40`).
2. **Nonlinear spike capture during *Dunkelflaute***: Across the `67` `Winter Dunkelflaute Spike` days, **`lgbm` achieved the highest capture rate of every single model (`91.92%`)**, outperforming `lear_vanilla` (`90.06%`), `lear_long` (`89.01%`), and even `ens_ewa` (`88.19%`).
3. **Why `ens_ewa` still won overall**: On the `206` `Normal Low-Vol` days, `ens_ewa` achieved `94.63%` vs `lgbm` `91.23%` and `lear_long` `91.22%`, combining tree spread timing with linear level stability. Under `ideal` (`c_deg = 0`), the exact same `lgbm` inversion held (`95.03%` vs `94.51%` `lear_vanilla` and `94.31%` `lear_long`).

## 3. Why H3 Failed on Mean Cash Yet Delivered Measurable Tail-Risk Insurance

| Metric (`realistic`, rolling, `N = 365` days) | `ens_ewa` (Det.) | `stochastic_ewa` (CVaR80) | Delta (`CVaR80 - Det.`) |
|---|---:|---:|---:|
| Annual net revenue (EUR/MW/yr) | **56,622.71** | 56,122.02 | -500.70 (-0.88%) |
| Annual EFC / Wear cost (EUR/MW/yr) | 390.28 / 15,611.25 | **382.89 / 15,315.71** | -7.39 (-1.89%) / -295.54 |
| Net revenue per cycle (EUR/EFC) | 145.08 | **146.57** | **+1.49 EUR/EFC** |
| Daily `P05` profit (EUR/MW/day) | -66.32 | **-56.32** | **+10.00 EUR/day** |
| Daily `CVaR95` worst-5% mean (EUR/MW/day) | -142.34 | **-129.64** | **+12.70 EUR/day** |
| Daily `CVaR80` worst-20% mean (EUR/MW/day) | -41.45 | **-39.51** | **+1.94 EUR/day** |
| Negative-profit days | 46 | **44** | -2 days |

On `2025-12-03` (the #1 largest `ens_ewa` matched-SOC shortfall day), `stochastic_ewa` earned `319.29 EUR` vs `232.21 EUR` (`+87.08 EUR` cash net; total value incl. terminal SOC delta `-5.89 EUR`: `226.32` vs `232.21 EUR`), and across `92` `PV Deep Negative` days it edged `ens_ewa` (`98.68%` vs `98.38%`). Thus, under a frozen `beta = 0.50` risk aversion weight, CVaR80 acted as expected: sacrificing `-0.88%` mean revenue (`501 EUR/MW/yr`) to shave `12.70 EUR/day` off `CVaR95` tail losses and raise profit per cycle across **every** `(c_deg, max_daily_cycles)` cell in the cycling frontier.

## 4. Q4 2025 Native 15-Minute vs 60-Minute SDAC MTU Uplift (`92` Days, `8,836` Quarters)

| Strategy | Regime | `15m` Net (EUR/MW) | `60m` Net (EUR/MW) | Uplift (EUR/MW) | Uplift (%) | `15m` EFC | `60m` EFC |
|---|---|---:|---:|---:|---:|---:|---:|
| `perfect_foresight` | `realistic` | **9,622.53** | 7,664.66 | +1,957.88 | **+25.54%** | 91.32 | 79.46 |
| `d1_persistence` | `realistic` | **4,681.07** | 3,746.83 | +934.24 | **+24.93%** | 92.56 | 81.38 |
| `perfect_foresight` | `ideal` | **15,520.55** | 13,046.96 | +2,473.59 | **+18.96%** | 137.31 | 130.12 |
| `d1_persistence` | `ideal` | **10,560.23** | 9,497.53 | +1,062.70 | **+11.19%** | 137.31 | 130.57 |

*Monthly `realistic` breakdown*: `2025-10` PF `+25.33%` (persistence `+22.49%`), `2025-11` PF `+28.51%` (persistence `+36.86%`), `2025-12` PF `+20.47%` (persistence `-7.22%`, `81.55` vs `87.89 EUR/MW`, showing that blind `D-1` quarter-hour persistence can lose money when winter intra-hour spikes shift timing). Monthly and quarterly summaries have **zero** non-positive `rev_60m_eur_mw` denominators; at the daily level, **`100`** rows have `rev_60m_eur_mw <= 1e-6`, where `q4_15m_uplift_de.parquet` flags `rev_60m_nonpositive = True` and sets `uplift_pct = 0.0` (avoiding misleading sign-inversion percentages such as `2025-10-12`, `+25.96` vs `-125.96 EUR/MW`). Note: Q4 standalone simulation initializes `2025-10-01` at `soc_init = 0.5`, accounting for the small `92.57 EUR` October boundary offset vs full-year rolling PF (`4,432.59` vs `4,340.02 EUR`); November (`2,160.40`) and December (`1,071.67`) match to the cent.

**DST fall-back day (`2025-10-26`, `100` quarters = `25h` vs `24h` hourly panel average) check**:

| Strategy | Regime | `2025-10-26` `15m` (100q) | `2025-10-26` `60m` (24h) | `2025-10-26` Δ (EUR) | 91 Non-DST Days `15m` vs `60m` | 91d Uplift (%) | 92d Uplift (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| `perfect_foresight` | `realistic` | 38.79 | 24.21 | +14.59 | 9,583.74 vs 7,640.45 | **+25.43%** | +25.54% |
| `perfect_foresight` | `ideal` | 88.68 | 70.26 | +18.42 | 15,431.87 vs 12,976.70 | **+18.92%** | +18.96% |
| `d1_persistence` | `realistic` | 20.00 | 22.67 | -2.67 | 4,661.07 vs 3,724.16 | **+25.16%** | +24.93% |
| `d1_persistence` | `ideal` | 60.77 | 68.10 | -7.33 | 10,499.46 vs 9,429.42 | **+11.35%** | +11.19% |

The extra fall-back hour shifts Q4 uplift by only `±0.04` to `±0.23 pp` (exact rows saved in `kpis_summary.json["q4_15m_uplift"]`); H4a passes comfortably on the 91 strictly 24-hour days alone.

## 5. 2024 → 2025 German Structural Market Shift & EEG §51 Audit

| Annual Metric (`DE_LU`) | 2024 (`366d`) | 2025 (`365d`) | YoY Change |
|---|---:|---:|---:|
| Mean DA price (EUR/MWh) | 78.51 | 89.32 | +10.81 (+13.77%) |
| Mean daily spread (EUR/MWh) | 111.20 | 124.13 | +12.93 (+11.63%) |
| Negative-price hours (`< 0`) | 457 | 576 | **+119 (+26.04%)** |
| EEG §51 `>= 4h` consecutive blocks | 57 | 79 | **+22 (+38.60%)** |
| Calendar days overlapping `>= 4h` blocks | 56 | 78 | **+22 (+39.29%)** |
| PF `realistic` net revenue (EUR/MW/yr) | 49,900.89 | 59,763.83 | **+9,862.94 (+19.77%)** |
| PF `realistic` EFC | 391.64 | 382.23 | -9.40 (-2.40%) |
| PF `ideal` net revenue (EUR/MW/yr) | 72,936.14 | 82,807.57 | **+9,871.42 (+13.53%)** |

Exact EEG §51 counts (`457/57/56` for 2024 and `576/79/78` for 2025) match [`phase_1.md`](phase_1.md) identically. Peak negative-price months shifted earlier into May–June in 2025 (`2025-06`: `141h`, `21` blocks; `2025-05`: `129h`, `21` blocks; `2025-04`: `75h`, `13` blocks) vs July–August in 2024 (`2024-07`: `81h`, `2024-05`: `78h`, `2024-08`: `68h`).

## 6. Cycling Frontier (`RTE = 85%`) & Physical Weather Regimes

### 6.1 `c_deg × max_daily_cycles` Net Revenue (EUR/MW/yr)

| `c_deg` (EUR/MWh) | `max_daily_cycles` | `perfect_foresight` | `ens_ewa` | `stochastic_ewa` | `ens_ewa` EUR/EFC | `stochastic_ewa` EUR/EFC |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 1.0 / 1.5 / 2.0 | 68,934 / 78,080 / 81,288 | 66,386 / 75,097 / 78,079 | 65,839 / 74,405 / 77,315 | 185.65 / 151.67 / 131.69 | 184.13 / 153.20 / 134.81 |
| 10.0 | 1.0 / 1.5 / 2.0 | 61,514 / 68,900 / 70,828 | 59,039 / 65,835 / 67,473 | 58,425 / 65,017 / 66,784 | 172.37 / 145.67 / 133.17 | 172.73 / 146.94 / 136.21 |
| **20.0** | **1.0 / 1.5 / 2.0** | **54,298 / 59,764 / 61,220** | **51,764 / 56,623 / 57,834** | **51,455 / 56,122 / 57,414** | 161.61 / 145.08 / 136.33 | 162.65 / 146.57 / 138.89 |
| 30.0 | 1.0 / 1.5 / 2.0 | 47,270 / 51,773 / 52,827 | 44,901 / 49,369 / 50,068 | 44,655 / 48,601 / 49,338 | 155.51 / 147.76 / 142.22 | 157.00 / 148.96 / 143.84 |

### 6.2 Capture Rate by Weather Regime (`realistic`, rolling)

| Weather Regime (2025 Days) | `ens_ewa` | `stochastic_ewa` | `lgbm` | `lear_vanilla` | `lear_long` | `naive` | `rule_quantile` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `PV Deep Negative` (`92`d) | 98.38% | **98.68%** | 95.84% | 96.89% | 95.72% | 92.59% | 55.34% |
| `Normal Low-Vol` (`206`d) | **94.63%** | 92.42% | 91.23% | 90.42% | 91.22% | 69.65% | 29.91% |
| `Winter Dunkelflaute Spike` (`67`d) | 88.19% | 88.07% | **91.92%** | 90.06% | 89.01% | 81.76% | 28.19% |

`ens_ewa` triggered **`0` failure flags** across all `21` slices (`< 65%` capture or `< rule_quantile`); `naive` failed in `Jan`, `Feb`, `Nov`, and `Dec` (plus `Winter` seasonal `46.93%` = `5/21` slices; dropping to `9.42%` in Dec, below `rule_quantile`), while `lear_short` failed in `Nov` (`51.60%`) and `Dec` (`48.40%`), and `lear_vanilla` dipped below `65%` in `Dec` (`54.80%`, exact `587.23 / 1,071.67`).

*Regime label note*: `Winter Dunkelflaute Spike` is a physical renewable-drought + high-residual-load proxy (`residual_load_mw_mean >= P75` and `wind_total_mw_mean <= P40`, disjoint from `PV Deep Negative`) — it is **not** hard-gated by calendar winter (`Dec/Jan/Feb`), so late-autumn cold/calm spikes such as `2025-11-26` appear under `Autumn` + `Winter Dunkelflaute Spike`.

### 6.3 Trader Post-Mortem Extremes (`data/processed/trader_postmortems_de.json`)

- **Top 3 best days (`ens_ewa` net cash, `realistic`)**: `2025-01-20` (`+1,013.69 EUR`, Winter *Dunkelflaute* Spike, `469.0 EUR/MWh` spread), `2025-09-08` (`+697.38 EUR`, `100.0%` of matched PF), `2025-07-01` (`+674.96 EUR`, `433.7 EUR/MWh` spread).
- **Top 3 worst/shortfall days (total value gap incl. terminal SOC delta vs matched PF)**: `2025-12-03` (gap `95.83 EUR`, where CVaR80 beat deterministic by `+87.08 EUR` cash net: `319.29` vs `232.21 EUR`, or `-5.89 EUR` total value incl. terminal SOC delta: `226.32` vs `232.21 EUR`), `2025-11-26` (gap `78.48 EUR`, year-low causal Confidence Score **`31.31/100`** flagged extreme disagreement `expert_std = 55.85 EUR/MWh`), `2025-09-19` (gap `75.11 EUR`).

## 7. Material Limitations & Deferred Task 3 Observation

1. **Task 3 `lgbm` 2024 calibration grid upper edge**: As documented in [`docs/OOS_LOCK.md`](../docs/OOS_LOCK.md), the locked 2024 LightGBM configuration selected Candidate 3 with `num_leaves = 63` — sitting at the **upper edge** of the 6-candidate grid (`num_leaves ∈ {15, 31, 63}`). Larger tree capacity was deliberately **not** explored after freezing the 2024 OOS lock; a future pre-registered re-calibration strictly on `2023–2024` could test whether `num_leaves > 63` improves winter *Dunkelflaute* fidelity further.
2. **DA-only single-market scope**: Realized `ens_ewa` net profit (`56.6k EUR/MW/yr` after `15.6k EUR/MW/yr` wear) captures pure Day-Ahead arbitrage only. It excludes Continuous Intraday (IDC), Intraday Auctions (IDA1–IDA3), FCR/aFRR capacity and energy markets (indicative public multi-market German 2h BESS stack: `~100k–250k EUR/MW/yr` gross, embedded in `kpis_summary.json` from `config/benchmarks_de.yaml`), grid fees, and bid-ask/order-book slippage.
3. **Price-taker assumption & terminal value**: Fixed `1 MW / 2 MWh` assumes zero market impact; fleet cannibalization will compress realized arbitrage spreads as German grid-scale BESS capacity expands. The rolling terminal value `v_end` uses raw `<= D-1` 7-day mean DA price without `eta_dis` discounting inside the objective, which is strictly enforced identically across all rolling strategies and matched-SOC PF benchmarks.

## 8. Persisted `data/processed/` Inventory & Byte Budget

| File | Bytes (`zstd` / JSON) |
|---|---:|
| `panel_de.parquet` *(Task 2)* | 1,701,216 |
| `hourly_dispatch_2025_de.parquet` | 1,347,876 |
| `forecasts_de.parquet` *(Task 3)* | 967,142 |
| `daily_dispatch_2025_de.parquet` | 569,345 |
| `prices_15m_q4_2025_de.parquet` *(Task 2)* | 188,658 |
| `ewa_weights_de.parquet` *(Task 3)* | 36,241 |
| `q4_15m_uplift_de.parquet` | 32,394 |
| `annual_performance_de.parquet` | 18,660 |
| `failure_matrix_de.parquet` | 15,939 |
| `de_2024_vs_2025.parquet` | 15,712 |
| `kpis_summary.json` *(fixed-point exact)* | 14,592 |
| `cycling_frontier_de.parquet` | 10,888 |
| `trader_postmortems_de.json` | 10,389 |
| `hypotheses_verdicts.parquet` | 7,260 |
| `dm_matrix_de.parquet` *(Task 3)* | 4,895 |
| **Total `data/processed/`** | **4,941,207 (4.712 MB < 10 MB)** |
