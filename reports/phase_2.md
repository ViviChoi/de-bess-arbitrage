# Phase 2 Report — 7-Model Forecasting Arena, Physical Ablation, Online EWA & 2024 OOS Lock

> **Status**: PASS — OOS lock `frozen_2024_oos` (SHA-256 `726b31495c799d44c10b2391e1d8d6b44b0d99d33daacdca0a768fe44c361b54`) frozen strictly on `2023–2024` BEFORE running 2025 out-of-sample evaluation (`323.57s`). Zero NaNs across all persisted outputs (`data/processed/` total `2.764 MB < 10 MB`).

## 1. Strict 2024 OOS Calibration & Lock Verification

- Full calibration tables (6-candidate LightGBM grid + 6-candidate EWA `eta` grid, covering both winter `Dec/Jan/Feb` and summer `Jun/Jul/Aug` 2024 with zero 2025 rows loaded) are frozen in [`docs/OOS_LOCK.md`](../docs/OOS_LOCK.md) and `config.yaml`.
- **Frozen LightGBM (`lgbm_retrain_days = 7`)**: `n_estimators = 300`, `learning_rate = 0.03`, `num_leaves = 63`, `min_child_samples = 50`, `subsample = 0.8`, `colsample_bytree = 0.8`, `random_state = 42`.
- **Frozen Online EWA (`[lear_short, lear_long, lgbm]`)**: `ewa_eta = 0.2`, `ewa_window_days = 30`, `ewa_shrinkage = 0.15`.
- **Frozen Uncertainty / CVaR**: `residual_window_days = 60`, `n_scenarios = 20`, `quantiles = [0.10, 0.50, 0.90]`, `cvar_alpha = 0.80`, `cvar_beta = 0.50`.
- **2024 Warm-Start Snapshot (strictly `<= 2024-12-31`)**: `naive` MAE `27.30`, `lear_vanilla` `12.94`, `lear_short` `13.91`, `lear_long` `13.23`, `lgbm` `14.93`, `ens_equal` `11.78`, `ens_ewa` **`11.59 EUR/MWh`** (`rMAE = 0.4248`). Warm-starting 2025 Online EWA and the trailing 60-day residual pool from gitignored `data/raw/forecasts_2024_de.parquet` eliminated cold-start NaNs on `2025-01-01`.
- **2025 Window Discipline**: `allow_expanding = False` enforced exact `721d` (`lear_vanilla`, `lear_long`) and `84d` (`lear_short`) calibration windows across all `365` days of 2025.

## 2. 2025 Out-of-Sample 7-Model Metrics (`365` Days, `8,760` Hours)

| Model | Features / Window | MAE | RMSE | rMAE | Spread MAE | Pinball `q50` | Pinball `[P10,P50,P90]` | Winter MAE | Summer MAE | sMAPE (%)* |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive` | EFP rule (Tue–Fri `D-1`, Sat–Mon `D-7`) | 27.4617 | 43.0885 | 1.0000 | 50.1877 | 13.7308 | — | 31.7660 | 20.4258 | 49.38% |
| `lear_vanilla` | `721d`, merged `load`, `ren_total` (`247` feat.) | 12.2418 | 20.0231 | 0.4458 | 29.9894 | 6.1209 | — | 12.4331 | 11.0362 | 29.35% |
| `lear_short` | `84d`, split `load`, `solar`, `wind_total` (`319` feat.) | 14.1108 | 23.2603 | 0.5138 | 32.4026 | 7.0554 | — | **12.2329** | 13.0259 | 32.34% |
| `lear_long` | `721d`, split `load`, `solar`, `wind_total` (`319` feat.) | 12.4816 | 20.0636 | 0.4545 | 30.8739 | 6.2408 | — | 12.4259 | 11.4925 | 29.58% |
| `lgbm` | Weekly retrain, split PV/W-On/W-Off + residual/ramp | 13.2450 | 21.7230 | 0.4823 | 28.0551 | 6.6225 | — | 14.8919 | 12.0566 | 29.74% |
| `ens_equal` | Equal `(1/3, 1/3, 1/3)` of `[short, long, lgbm]` | 11.5249 | 19.0421 | 0.4197 | **27.9998** | 5.7625 | — | 11.4230 | 10.6627 | 28.21% |
| **`ens_ewa`** | Online EWA (`W=30d, eta=0.2, s=0.15`) | **11.4218** | **18.9038** | **0.4159** | 28.1868 | **5.7109** | **3.9211** | **11.3910** | **10.6339** | **28.04%** |

*All errors in `EUR/MWh` except dimensionless `rMAE` and `sMAPE (%)`. Winter = `{Dec, Jan, Feb}`, Summer = `{Jun, Jul, Aug}`. Pinball `[P10, P50, P90]` applies to `ens_ewa`'s trailing 60-day causal residual band (`q10=2.8322`, `q50=5.7580`, `q90=3.1731 EUR/MWh`, empirical 80% coverage **`77.75%`** = `6,811 / 8,760` hours).*

## 3. Physical Ablation & Model Diversity Findings

1. **`lear_vanilla` vs `lear_long` (merged vs split renewables in linear Lasso)**: Adding 72 split exogenous columns (`247 → 319`) did **not** lower 2025 hourly MAE (`12.2418` vs `12.4816 EUR/MWh`, one-sided `norm=1` DM `p = 0.0260` favoring `lear_vanilla`; `norm=2` `p = 0.4439`, non-significant; note unadjusted `ddof=0` daily loss variance lacks Newey-West/HAC serial-correlation adjustment on this borderline `norm=1` pair) or Spread MAE (`29.9894` vs `30.8739`). This sets up an unvarnished test of **H1** in Task 4: whether split fundamentals still improve economic BESS capture rate despite slightly worse point MAE.
2. **Complementary Linear vs Tree Bias (`lgbm` vs `lear_long`)**: `lgbm` lagged `lear_long` on hourly MAE (`13.2450` vs `12.4816`, `norm=1` DM `p = 0.9637`), yet beat **all three** individual linear models on daily **Spread MAE** (`28.0551` vs `29.9894` `lear_vanilla`, `30.8739` `lear_long`, `32.4026` `lear_short`).
3. **Ensemble Dominance (`ens_equal` vs `ens_ewa`)**: Combining the three heterogeneous experts `[lear_short, lear_long, lgbm]` cut MAE by `0.72`–`0.82 EUR/MWh` below the best single model (`lear_vanilla`). Online EWA beat equal-weight significantly under both `norm=1` (`DM = 2.9187`, `p = 0.0018`) and `norm=2` (`p = 0.0140`), while `ens_equal` edged `ens_ewa` on Spread MAE (`28.00` vs `28.19`).

## 4. Multivariate Diebold-Mariano One-Sided p-Values (2025)

*Convention: `H1` = **column** model is significantly more accurate than **row** model (daily multivariate loss differential across 24h, `N = 365` days; follows Lago et al. 2021 unadjusted `ddof=0` daily variance — strongly separated pairs are robust, while borderline pairs such as `lear_vanilla` vs `lear_long` `norm=1` `p = 0.0260` would benefit from a Newey-West/HAC check).*

### `norm=1` (Daily MAE Differential)

| Row \ Col | `naive` | `lear_vanilla` | `lear_short` | `lear_long` | `lgbm` | `ens_equal` | `ens_ewa` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive` | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `lear_vanilla` | 1.0000 | 1.0000 | 1.0000 | 0.9740 | 0.9929 | 0.0000 | 0.0000 |
| `lear_short` | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0283 | 0.0000 | 0.0000 |
| `lear_long` | 1.0000 | 0.0260 | 1.0000 | 1.0000 | 0.9637 | 0.0000 | 0.0000 |
| `lgbm` | 1.0000 | 0.0071 | 0.9717 | 0.0363 | 1.0000 | 0.0000 | 0.0000 |
| `ens_equal` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0018 |
| `ens_ewa` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.9982 | 1.0000 |

### `norm=2` (Daily MSE Differential)

| Row \ Col | `naive` | `lear_vanilla` | `lear_short` | `lear_long` | `lgbm` | `ens_equal` | `ens_ewa` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `naive` | 1.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| `lear_vanilla` | 1.0000 | 1.0000 | 1.0000 | 0.5561 | 0.9248 | 0.0049 | 0.0025 |
| `lear_short` | 1.0000 | 0.0000 | 1.0000 | 0.0000 | 0.0879 | 0.0000 | 0.0000 |
| `lear_long` | 1.0000 | 0.4439 | 1.0000 | 1.0000 | 0.9172 | 0.0048 | 0.0024 |
| `lgbm` | 1.0000 | 0.0752 | 0.9121 | 0.0828 | 1.0000 | 0.0033 | 0.0017 |
| `ens_equal` | 1.0000 | 0.9951 | 1.0000 | 0.9952 | 0.9967 | 1.0000 | 0.0140 |
| `ens_ewa` | 1.0000 | 0.9975 | 1.0000 | 0.9976 | 0.9983 | 0.9860 | 1.0000 |

Key test statistics (`norm=1`): `lear_long` vs `naive` `DM = 14.6058` (`p = 1.29e-48`); `ens_ewa` vs `naive` `DM = 16.0049` (`p = 5.90e-58`); `ens_ewa` vs `lear_long` `DM = 5.8173` (`p = 2.99e-09`); `ens_ewa` vs `lgbm` `DM = 6.0096` (`p = 9.30e-10`); `ens_ewa` vs `ens_equal` `DM = 2.9187` (`p = 1.76e-03`).

## 5. Online EWA Weight Dynamics & Uncertainty Diagnostics (2025)

| Metric | Mean | Std | Min | P25 | Median | P75 | Max |
|---|---:|---:|---:|---:|---:|---:|---:|
| `w_lear_short` | 0.2865 | 0.0644 | 0.1780 | 0.2302 | 0.2791 | 0.3397 | 0.4226 |
| `w_lear_long` | 0.3736 | 0.0469 | 0.2718 | 0.3416 | 0.3773 | 0.4052 | 0.4795 |
| `w_lgbm` | 0.3399 | 0.0788 | 0.1788 | 0.2540 | 0.3628 | 0.4054 | 0.4683 |
| `confidence_score` (`[0, 100]`) | 58.4355 | 4.8972 | 31.3082 | 56.0744 | 58.9077 | 61.7427 | 69.0753 |
| `p90_p10_spread_eur_mwh` | 33.9644 | 3.9126 | 26.1147 | 31.5378 | 33.4259 | 35.6367 | 44.5571 |
| `expert_std_mean_eur_mwh` | 9.3817 | 4.8668 | 3.1375 | 6.4574 | 8.4007 | 11.0843 | 55.8485 |

- **Zero weight collapse**: Under `shrinkage = 0.15` (bounds `[0.05, 0.90]`), every expert stayed between `17.8%` and `48.0%` throughout 2025.
- **Extreme causal disagreement example — `2025-11-26`** (min Confidence Score `31.31`, max `expert_std_mean = 55.85 EUR/MWh`): following a high-price `D-1` spike (`naive` `300–373 EUR/MWh`), `lgbm` predicted `328–416 EUR/MWh` during peak hours while `lear_short` (`131–193`) and `lear_long` (`178–222`) mean-reverted sharply; actual prices settled between them (`165–295 EUR/MWh`), and `ens_ewa` tracked the peak (`279.88` vs `294.61`).
- **Highest confidence day**: `2025-12-31` (`confidence_score = 69.08`, `expert_std_mean = 3.65 EUR/MWh`).

## 6. `sMAPE` Negative-Price Distortion Caveat (`ens_ewa`, 2025)

Symmetric MAPE (`200 * |y - y_hat| / (|y| + |y_hat|)`) breaks down in `DE_LU` whenever day-ahead prices cross zero or turn negative (`576` negative hours in 2025):

| Slice (`ens_ewa`, 2025) | Hours (`n`) | `sMAPE` (%) |
|---|---:|---:|
| All hours | 8,760 | 28.04% |
| `price >= 20 EUR/MWh` | 7,601 | **11.54%** |
| `price < 0 EUR/MWh` | 576 | **139.49%** |
| `|price| < 10 EUR/MWh` | 856 | **161.26%** |
| Opposite sign (`y * y_hat < 0`) | 248 | **200.00%** |

Consequently, `MAE`, `RMSE`, `rMAE`, `Spread MAE`, `Pinball`, and economic BESS capture rate (Task 4) — not `sMAPE` — are the primary evaluation metrics.

## 7. Persisted Artifacts & Storage Budget

| File (`data/processed/`) | Rows | Columns | NaNs | Bytes (`zstd`) |
|---|---:|---:|---:|---:|
| `panel_de.parquet` *(Task 2)* | 26,304 | 21 | 0 | 1,701,216 |
| `prices_15m_q4_2025_de.parquet` *(Task 2)* | 8,836 | 7 | 0 | 188,658 |
| `forecasts_de.parquet` | 8,760 | 19 | 0 | 967,142 |
| `ewa_weights_de.parquet` | 365 | 10 | 0 | 36,241 |
| `dm_matrix_de.parquet` | 98 | 5 | 0 | 4,895 |
| **Total `data/processed/`** | — | — | **0** | **2,898,152 (2.764 MB)** |

*(Warm-start cache `data/raw/forecasts_2024_de.parquet` and `data/raw/lear_2024_base_de.parquet` remain gitignored.)*
