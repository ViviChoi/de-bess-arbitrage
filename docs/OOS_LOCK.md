# 2024 Out-of-Sample Hyperparameter Lock (`docs/OOS_LOCK.md`)

> **Lock Status**: `frozen_2024_oos`
> **Canonical SHA-256**: `726b31495c799d44c10b2391e1d8d6b44b0d99d33daacdca0a768fe44c361b54`
> **Calibration Scope**: Strictly **2023–2024** `DE_LU` hourly panel (`17,544` rows; `year <= 2024`, zero 2025 rows loaded or inspected during tuning).
> **Validation Window**: Full 2024 calendar year (`2024-01-01` .. `2024-12-31`, `366` days / `8,784` hours, covering both winter `Dec/Jan/Feb` and summer `Jun/Jul/Aug` 2024).

## 1. Frozen Protocol & Canonical Hash Guard

All hyperparameters listed in Section 2 are hashed via `de_bess.config.compute_oos_lock_hash(config)` (canonical JSON: `sort_keys=True, separators=(",", ":"), allow_nan=False`). Any modification to forecasting, EWA, scenario, or CVaR parameters causes `verify_oos_lock(config)` to abort before generating or settling 2025 out-of-sample runs.

**Rule**: Once 2025 out-of-sample evaluation runs begin, zero post-hoc retuning is permitted.

## 2. Frozen Hyperparameters (Exact Locked Payload)

```json
{
  "forecasting": {
    "calibration_years": [2023, 2024],
    "ewa_eta": 0.2,
    "ewa_shrinkage": 0.15,
    "ewa_window_days": 30,
    "lear_ic_criterion": "aic",
    "lear_long_days": 721,
    "lear_max_iter": 2500,
    "lear_short_days": 84,
    "lear_vanilla_days": 721,
    "lgbm_params": {
      "colsample_bytree": 0.8,
      "learning_rate": 0.03,
      "min_child_samples": 50,
      "n_estimators": 300,
      "num_leaves": 63,
      "random_state": 42,
      "subsample": 0.8
    },
    "lgbm_retrain_days": 7,
    "n_scenarios": 20,
    "oos_test_year": 2025,
    "quantiles": [0.1, 0.5, 0.9],
    "residual_window_days": 60
  },
  "optimization": {
    "cvar_alpha": 0.8,
    "cvar_beta": 0.5,
    "failure_capture_threshold": 0.65,
    "rule_quantile_high": 0.8,
    "rule_quantile_lookback_days": 7,
    "rule_quantile_low": 0.2,
    "terminal_value_lookback_days": 7
  }
}
```

Additional fixed structural constants (non-tuned):
- **3-expert ensemble**: `[lear_short, lear_long, lgbm]` (`lear_vanilla` = merged 2-exog ablation baseline; `naive` = Lago et al. 2021 Tue–Fri `D-1`, Sat–Mon `D-7` baseline).
- **2024 validation expanding-window guard**: `lear_long` and `lear_vanilla` use `allow_expanding=True` (`358`–`714` training rows, all in `n > p` `LassoLarsIC` regime) strictly during 2024 validation so all four seasons of 2024 are covered; `allow_expanding=False` enforces exact `721d` / `84d` windows on every day of 2025.
- **Deterministic 20-scenario pool**: SHA-256 day-seeded sampling (`random_state=42`, `replace=False` when `n >= 20`) of complete 24h `<= D-1` residual vectors (`residual_window_days=60`).
- **Daily Confidence Score**: `100 / (1 + (0.5 * mean(P90 - P10) + 0.5 * 2 * z_0.90 * mean(expert_std)) / 40.0)`, bounded `[0, 100]`, strictly causal.

## 3. 2024 LightGBM Calibration Grid (Strict `2023–2024` Isolation)

*Selection criterion: lowest full-year 2024 hourly MAE (EUR/MWh), checking winter and summer 2024 consistency.*

| Candidate | `n_estimators` | `learning_rate` | `num_leaves` | `min_child_samples` | MAE | RMSE | rMAE | Spread MAE | Winter MAE | Summer MAE | Selected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0 | 300 | 0.05 | 15 | 30 | 15.2640 | 26.2377 | 0.5592 | 27.4903 | 19.2536 | 14.4906 | — |
| 1 | 300 | 0.05 | 31 | 30 | 15.1094 | 25.9117 | 0.5535 | 27.5056 | 18.5621 | 14.5620 | — |
| 2 | 300 | 0.03 | 31 | 30 | 15.0072 | 25.7925 | 0.5498 | 27.3324 | 18.3458 | 14.5140 | — |
| **3** | **300** | **0.03** | **63** | **50** | **14.9320** | **26.4537** | **0.5470** | **27.7016** | **18.0109** | **14.5031** | **YES** |
| 4 | 400 | 0.03 | 31 | 20 | 14.9715 | 25.6252 | 0.5485 | 27.1347 | 18.2827 | 14.4572 | — |
| 5 | 300 | 0.05 | 31 | 50 | 15.2529 | 26.6615 | 0.5588 | 27.4391 | 18.7726 | 14.6161 | — |

## 4. 2024 Online EWA `eta` Calibration Grid (`window=30d`, `shrinkage=0.15` Fixed)

| `ewa_eta` | MAE | RMSE | rMAE | Spread MAE | Winter MAE | Summer MAE | Mean `w_short` | Mean `w_long` | Mean `w_lgbm` | Selected |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| 0.05 | 11.7068 | 24.6371 | 0.4289 | 25.9880 | 13.3920 | 11.7546 | 0.3375 | 0.3441 | 0.3184 | — |
| 0.10 | 11.6510 | 24.6228 | 0.4268 | 25.9909 | 13.2479 | 11.7506 | 0.3417 | 0.3539 | 0.3044 | — |
| **0.20** | **11.5948** | **24.6291** | **0.4248** | **26.0246** | **13.0685** | **11.7609** | **0.3494** | **0.3711** | **0.2795** | **YES** |
| 0.50 | 11.6617 | 24.8024 | 0.4272 | 26.5165 | 12.9228 | 11.8590 | 0.3624 | 0.4107 | 0.2269 | — |
| 1.00 | 11.8818 | 25.1535 | 0.4353 | 27.3625 | 12.9187 | 12.0621 | 0.3620 | 0.4574 | 0.1806 | — |
| 2.00 | 12.1482 | 25.5610 | 0.4450 | 28.1331 | 13.0420 | 12.3823 | 0.3526 | 0.4976 | 0.1498 | — |

## 5. 2024 Full-Year 7-Model Validation Snapshot (Calibration Period Only)

| Model | MAE | RMSE | rMAE | Spread MAE | Pinball `q50` | sMAPE (%) | Winter MAE | Summer MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `naive` | 27.2965 | 43.2745 | 1.0000 | 43.7157 | 13.6483 | 52.95% | 31.6141 | 23.5493 |
| `lear_vanilla` | 12.9400 | 26.9698 | 0.4741 | 30.9350 | 6.4700 | 29.49% | 15.1214 | 12.4236 |
| `lear_short` | 13.9143 | 27.0993 | 0.5097 | 27.3721 | 6.9571 | 30.74% | 13.9193 | 13.3187 |
| `lear_long` | 13.2305 | 26.5775 | 0.4847 | 31.1563 | 6.6152 | 29.93% | 15.0410 | 12.8662 |
| `lgbm` | 14.9320 | 26.4537 | 0.5470 | 27.7016 | 7.4660 | 31.63% | 18.0109 | 14.5031 |
| `ens_equal` | 11.7799 | 24.6652 | 0.4316 | 25.9984 | 5.8899 | 27.24% | 13.5737 | 11.7640 |
| `ens_ewa` | 11.5948 | 24.6291 | 0.4248 | 26.0246 | 5.7974 | 27.00% | 13.0685 | 11.7609 |

*All errors in EUR/MWh except dimensionless rMAE and sMAPE (%). Calibration elapsed: `432.17s`. No 2025 out-of-sample rows or results appear in this document.*
