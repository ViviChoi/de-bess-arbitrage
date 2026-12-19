"""Orchestration for strict 2023-2024 OOS calibration, lock freeze & 2025 7-model arena."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from de_bess.config import REPO_ROOT, resolve_within_repo, verify_oos_lock
from de_bess.models.ensemble import (
    EXPERT_MODELS,
    MODEL_NAMES,
    compute_dm_matrix,
    compute_forecast_metrics,
    compute_online_ewa_weights,
    compute_residual_uncertainty,
    mean_pinball_loss,
    predict_weekly_naive,
)
from de_bess.models.lear import LEAR_MODEL_SPECS, forecast_lear_rolling
from de_bess.models.lgbm_mlf import forecast_lgbm_rolling

_LGBM_CALIBRATION_GRID: tuple[dict[str, Any], ...] = (
    {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 30, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42},
    {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 30, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42},
    {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 30, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42},
    {"n_estimators": 300, "learning_rate": 0.03, "num_leaves": 63, "min_child_samples": 50, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42},
    {"n_estimators": 400, "learning_rate": 0.03, "num_leaves": 31, "min_child_samples": 20, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42},
    {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50, "subsample": 0.8, "colsample_bytree": 0.8, "random_state": 42},
)

_EWA_ETA_GRID: tuple[float, ...] = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0)


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink target: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part") as tmp:
            tmp_path = Path(tmp.name)
        df.to_parquet(tmp_path, index=False, compression="zstd")
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def _seasonal_mae(df: pd.DataFrame, model_col: str) -> dict[str, float]:
    abs_err = np.abs(df["price_da_eur_mwh"].to_numpy() - df[model_col].to_numpy())
    months = df["month"].to_numpy()
    winter_mask = np.isin(months, [1, 2, 12])
    summer_mask = np.isin(months, [6, 7, 8])
    return {
        "full": float(np.mean(abs_err)) if len(abs_err) > 0 else float("nan"),
        "winter": float(np.mean(abs_err[winter_mask])) if np.any(winter_mask) else float("nan"),
        "summer": float(np.mean(abs_err[summer_mask])) if np.any(summer_mask) else float("nan"),
    }


def _assemble_expert_frame(
    panel_slice: pd.DataFrame,
    target_dates: pd.DatetimeIndex,
    naive_df: pd.DataFrame,
    lear_dfs: dict[str, pd.DataFrame],
    lgbm_df: pd.DataFrame,
) -> pd.DataFrame:
    base = panel_slice.loc[
        panel_slice["timestamp_de"].dt.normalize().isin(target_dates),
        ["timestamp_de", "date", "year", "month", "day_of_week", "hour", "price_da_eur_mwh"],
    ].copy()
    merged = base.merge(naive_df, on="timestamp_de", how="inner")
    for name in ("lear_vanilla", "lear_short", "lear_long"):
        merged = merged.merge(lear_dfs[name], on="timestamp_de", how="inner")
    merged = merged.merge(lgbm_df, on="timestamp_de", how="inner")
    merged["ens_equal"] = merged[list(EXPERT_MODELS)].mean(axis=1)
    merged["expert_std"] = merged[list(EXPERT_MODELS)].std(axis=1, ddof=1)
    return merged.sort_values("timestamp_de").reset_index(drop=True)


def calibrate_2024_oos(
    panel: pd.DataFrame,
    config: dict[str, Any],
    max_workers: int = 8,
    base_lear_cache_path: Path | None = None,
) -> dict[str, Any]:
    """Calibrate LightGBM & EWA eta strictly on 2023-2024 (zero 2025 rows touched)."""
    # Hard isolation: drop any row with year >= oos_test_year BEFORE anything else
    oos_year = int(config["forecasting"]["oos_test_year"])
    panel_cal = panel.loc[panel["year"] < oos_year].copy().reset_index(drop=True)
    if int(panel_cal["year"].max()) >= oos_year:
        raise ValueError("Calibration panel must exclude all OOS test-year rows.")
    if sorted(panel_cal["year"].unique().tolist()) != list(config["forecasting"]["calibration_years"]):
        raise ValueError(
            f"Expected calibration years {config['forecasting']['calibration_years']}, "
            f"got {sorted(panel_cal['year'].unique().tolist())}."
        )

    val_dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    fc_cfg = config["forecasting"]
    naive_2024 = predict_weekly_naive(panel_cal, val_dates)

    # Fit or load fixed-spec 2024 LEAR forecasts (lear_vanilla, lear_short, lear_long)
    lear_2024: dict[str, pd.DataFrame] = {}
    if base_lear_cache_path is not None and base_lear_cache_path.exists():
        cached = pd.read_parquet(base_lear_cache_path)
        for name in ("lear_vanilla", "lear_short", "lear_long"):
            lear_2024[name] = cached[["timestamp_de", name]].copy()
    else:
        for name, spec in LEAR_MODEL_SPECS.items():
            window = int(fc_cfg[str(spec["window_config_key"])])
            lear_2024[name] = forecast_lear_rolling(
                panel=panel_cal,
                target_dates=val_dates,
                model_name=name,
                calibration_window=window,
                exog_cols=list(spec["exog_cols"]),  # type: ignore[arg-type]
                criterion=str(fc_cfg["lear_ic_criterion"]),
                max_iter=int(fc_cfg["lear_max_iter"]),
                allow_expanding=True,
                max_workers=max_workers,
            )
        if base_lear_cache_path is not None:
            cache_df = lear_2024["lear_vanilla"].merge(lear_2024["lear_short"], on="timestamp_de").merge(
                lear_2024["lear_long"], on="timestamp_de"
            )
            _atomic_write_parquet(cache_df, base_lear_cache_path)

    # Bounded LightGBM grid strictly on 2024 (covering winter + summer 2024)
    retrain_days = int(fc_cfg["lgbm_retrain_days"])
    lgbm_results: list[dict[str, Any]] = []
    best_lgbm_mae = float("inf")
    best_lgbm_params: dict[str, Any] = {}
    best_lgbm_df: pd.DataFrame | None = None

    panel_2024_base = panel_cal.loc[
        panel_cal["year"] == 2024, ["timestamp_de", "month", "price_da_eur_mwh"]
    ].merge(naive_2024, on="timestamp_de")

    for idx, params in enumerate(_LGBM_CALIBRATION_GRID):
        pred_df = forecast_lgbm_rolling(
            panel=panel_cal,
            target_dates=val_dates,
            lgbm_params=params,
            retrain_days=retrain_days,
            n_jobs=1,
        )
        eval_df = panel_2024_base.merge(pred_df, on="timestamp_de")
        m = compute_forecast_metrics(
            y_true=eval_df["price_da_eur_mwh"].to_numpy(),
            y_pred=eval_df["lgbm"].to_numpy(),
            y_naive=eval_df["naive"].to_numpy(),
        )
        seas = _seasonal_mae(eval_df, "lgbm")
        rec = {
            "candidate": idx,
            "n_estimators": params["n_estimators"],
            "learning_rate": params["learning_rate"],
            "num_leaves": params["num_leaves"],
            "min_child_samples": params["min_child_samples"],
            "mae": m["mae"],
            "rmse": m["rmse"],
            "rmae": m["rmae"],
            "spread_mae": m["spread_mae"],
            "winter_mae": seas["winter"],
            "summer_mae": seas["summer"],
        }
        lgbm_results.append(rec)
        if m["mae"] < best_lgbm_mae:
            best_lgbm_mae = m["mae"]
            best_lgbm_params = dict(params)
            best_lgbm_df = pred_df

    assert best_lgbm_df is not None
    assembled_2024 = _assemble_expert_frame(panel_cal, val_dates, naive_2024, lear_2024, best_lgbm_df)

    # Bounded EWA eta grid strictly on 2024 (shrinkage=0.15 and window=30 fixed)
    ewa_window = int(fc_cfg["ewa_window_days"])
    ewa_shrinkage = float(fc_cfg["ewa_shrinkage"])
    ewa_results: list[dict[str, Any]] = []
    best_eta = float(_EWA_ETA_GRID[0])
    best_ewa_mae = float("inf")
    best_ewa_weights: pd.DataFrame | None = None
    best_ewa_full: pd.DataFrame | None = None

    for eta in _EWA_ETA_GRID:
        w_df = compute_online_ewa_weights(
            assembled_2024,
            eval_dates=val_dates,
            eta=eta,
            window_days=ewa_window,
            shrinkage=ewa_shrinkage,
        )
        joined = assembled_2024.merge(w_df[["date", "w_lear_short", "w_lear_long", "w_lgbm"]], on="date")
        joined["ens_ewa"] = (
            joined["w_lear_short"] * joined["lear_short"]
            + joined["w_lear_long"] * joined["lear_long"]
            + joined["w_lgbm"] * joined["lgbm"]
        )
        m = compute_forecast_metrics(
            y_true=joined["price_da_eur_mwh"].to_numpy(),
            y_pred=joined["ens_ewa"].to_numpy(),
            y_naive=joined["naive"].to_numpy(),
        )
        seas = _seasonal_mae(joined, "ens_ewa")
        ewa_results.append(
            {
                "ewa_eta": eta,
                "mae": m["mae"],
                "rmse": m["rmse"],
                "rmae": m["rmae"],
                "spread_mae": m["spread_mae"],
                "winter_mae": seas["winter"],
                "summer_mae": seas["summer"],
                "mean_w_lear_short": float(w_df["w_lear_short"].mean()),
                "mean_w_lear_long": float(w_df["w_lear_long"].mean()),
                "mean_w_lgbm": float(w_df["w_lgbm"].mean()),
            }
        )
        if m["mae"] < best_ewa_mae:
            best_ewa_mae = m["mae"]
            best_eta = float(eta)
            best_ewa_weights = w_df
            best_ewa_full = joined

    assert best_ewa_weights is not None and best_ewa_full is not None

    # Full 2024 7-model summary table
    summary_2024: list[dict[str, Any]] = []
    for name in MODEL_NAMES:
        m = compute_forecast_metrics(
            y_true=best_ewa_full["price_da_eur_mwh"].to_numpy(),
            y_pred=best_ewa_full[name].to_numpy(),
            y_naive=best_ewa_full["naive"].to_numpy(),
        )
        seas = _seasonal_mae(best_ewa_full, name)
        summary_2024.append({"model": name, **m, "winter_mae": seas["winter"], "summer_mae": seas["summer"]})

    # Add causal uncertainty columns to 2024 forecast frame (skipping day 1 zero-history by using equal/0 residuals)
    eval_2024_unc_dates = val_dates[1:]
    unc_2024, _ = compute_residual_uncertainty(
        best_ewa_full,
        eval_dates=eval_2024_unc_dates,
        residual_window_days=int(fc_cfg["residual_window_days"]),
        n_scenarios=int(fc_cfg["n_scenarios"]),
        quantiles=tuple(fc_cfg["quantiles"]),
        random_state=int(best_lgbm_params["random_state"]),
    )
    day0_mask = best_ewa_full["date"] == "2024-01-01"
    day0_df = best_ewa_full.loc[day0_mask, ["timestamp_de", "date", "ens_ewa", "expert_std"]].copy()
    day0_df["p10_eur_mwh"] = day0_df["ens_ewa"]
    day0_df["p50_eur_mwh"] = day0_df["ens_ewa"]
    day0_df["p90_eur_mwh"] = day0_df["ens_ewa"]
    day0_df["confidence_score"] = 50.0
    day0_df["p90_p10_spread_eur_mwh"] = 0.0
    day0_df["expert_std_mean_eur_mwh"] = float(day0_df["expert_std"].mean())
    unc_2024_all = pd.concat(
        [
            day0_df[["timestamp_de", "date", "p10_eur_mwh", "p50_eur_mwh", "p90_eur_mwh", "confidence_score", "p90_p10_spread_eur_mwh", "expert_std_mean_eur_mwh"]],
            unc_2024,
        ],
        ignore_index=True,
    )
    forecasts_2024 = best_ewa_full.merge(
        unc_2024_all[["timestamp_de", "p10_eur_mwh", "p50_eur_mwh", "p90_eur_mwh", "confidence_score"]],
        on="timestamp_de",
    ).sort_values("timestamp_de").reset_index(drop=True)

    return {
        "best_lgbm_params": best_lgbm_params,
        "best_ewa_eta": best_eta,
        "lgbm_grid": pd.DataFrame(lgbm_results),
        "ewa_grid": pd.DataFrame(ewa_results),
        "summary_2024": pd.DataFrame(summary_2024),
        "forecasts_2024": forecasts_2024,
        "ewa_weights_2024": best_ewa_weights,
    }


def run_forecasting_arena(
    panel: pd.DataFrame,
    config: dict[str, Any],
    forecasts_2024_df: pd.DataFrame | None = None,
    max_workers: int = 8,
    save_outputs: bool = True,
    base_dir: Path | None = None,
    eval_dates: list[pd.Timestamp] | pd.DatetimeIndex | None = None,
) -> dict[str, Any]:
    """Verify 2024 OOS SHA-256 lock, then run warm-started 2025 7-model forecasting arena."""
    lock_digest = verify_oos_lock(config, require_frozen=True)
    root = (REPO_ROOT if base_dir is None else Path(base_dir)).resolve()
    fc_cfg = config["forecasting"]
    raw_dir = resolve_within_repo(config["data"]["raw_dir"], base_dir=root)
    proc_dir = resolve_within_repo(config["data"]["processed_dir"], base_dir=root)

    # Load or generate 2024 warm-start forecast history (strictly <= 2024-12-31)
    if forecasts_2024_df is None:
        warm_path = raw_dir / "forecasts_2024_de.parquet"
        if not warm_path.exists():
            raise FileNotFoundError(
                f"2024 warm-start forecast cache missing at {warm_path}; run 2024 calibration first."
            )
        forecasts_2024_df = pd.read_parquet(warm_path)
    oos_year = int(fc_cfg["oos_test_year"])
    warm_ts = pd.to_datetime(forecasts_2024_df["timestamp_de"])
    if warm_ts.dt.tz is not None:
        warm_ts = warm_ts.dt.tz_localize(None)
    if int(warm_ts.dt.year.max()) >= oos_year:
        raise ValueError("forecasts_2024_df must contain strictly pre-2025 rows.")
    warm_req_days = max(int(fc_cfg["ewa_window_days"]), int(fc_cfg["residual_window_days"]))
    expected_warm_end = pd.Timestamp(f"{oos_year - 1}-12-31")
    expected_warm_days = pd.date_range(
        expected_warm_end - pd.Timedelta(days=warm_req_days - 1),
        expected_warm_end,
        freq="D",
    )
    warm_day_counts = warm_ts.dt.normalize().value_counts()
    missing_warm = [
        d.strftime("%Y-%m-%d")
        for d in expected_warm_days
        if int(warm_day_counts.get(d, 0)) != 24
    ]
    if missing_warm:
        raise ValueError(
            f"forecasts_2024_df must cover {warm_req_days} contiguous 24h trailing days "
            f"ending {expected_warm_end.date()}; missing/incomplete sample: {missing_warm[:3]}"
        )

    if eval_dates is None:
        test_dates = pd.date_range(f"{oos_year}-01-01", f"{oos_year}-12-31", freq="D")
    else:
        test_dates = pd.DatetimeIndex(
            sorted(
                {
                    pd.Timestamp(d).tz_localize(None).normalize()
                    if getattr(pd.Timestamp(d), "tzinfo", None) is not None
                    else pd.Timestamp(d).normalize()
                    for d in eval_dates
                }
            )
        )
        if len(test_dates) == 0:
            raise ValueError("eval_dates must not be empty.")
        if int(test_dates.year.min()) < oos_year or int(test_dates.year.max()) > oos_year:
            raise ValueError(f"eval_dates must lie strictly within oos_test_year={oos_year}.")

    naive_2025 = predict_weekly_naive(panel, test_dates)
    lear_2025: dict[str, pd.DataFrame] = {}
    for name, spec in LEAR_MODEL_SPECS.items():
        window = int(fc_cfg[str(spec["window_config_key"])])
        # allow_expanding=False enforces exact 721d / 84d calibration windows across all 365 days of 2025
        lear_2025[name] = forecast_lear_rolling(
            panel=panel,
            target_dates=test_dates,
            model_name=name,
            calibration_window=window,
            exog_cols=list(spec["exog_cols"]),  # type: ignore[arg-type]
            criterion=str(fc_cfg["lear_ic_criterion"]),
            max_iter=int(fc_cfg["lear_max_iter"]),
            allow_expanding=False,
            max_workers=max_workers,
        )

    lgbm_2025 = forecast_lgbm_rolling(
        panel=panel,
        target_dates=test_dates,
        lgbm_params=dict(fc_cfg["lgbm_params"]),
        retrain_days=int(fc_cfg["lgbm_retrain_days"]),
        n_jobs=1,
    )

    assembled_2025 = _assemble_expert_frame(panel, test_dates, naive_2025, lear_2025, lgbm_2025)

    # Combine 2024 + 2025 strictly for causal <= D-1 warm-start of EWA weights & 60d residual pool
    shared_cols = [
        "timestamp_de",
        "date",
        "year",
        "month",
        "day_of_week",
        "hour",
        "price_da_eur_mwh",
        "naive",
        "lear_vanilla",
        "lear_short",
        "lear_long",
        "lgbm",
        "ens_equal",
        "expert_std",
    ]
    combined = pd.concat(
        [forecasts_2024_df.loc[:, shared_cols], assembled_2025.loc[:, shared_cols]],
        ignore_index=True,
    ).sort_values("timestamp_de").reset_index(drop=True)

    ewa_2025 = compute_online_ewa_weights(
        combined,
        eval_dates=test_dates,
        eta=float(fc_cfg["ewa_eta"]),
        window_days=int(fc_cfg["ewa_window_days"]),
        shrinkage=float(fc_cfg["ewa_shrinkage"]),
    )
    eval_with_ewa = assembled_2025.merge(
        ewa_2025[["date", "w_lear_short", "w_lear_long", "w_lgbm"]], on="date"
    )
    eval_with_ewa["ens_ewa"] = (
        eval_with_ewa["w_lear_short"] * eval_with_ewa["lear_short"]
        + eval_with_ewa["w_lear_long"] * eval_with_ewa["lear_long"]
        + eval_with_ewa["w_lgbm"] * eval_with_ewa["lgbm"]
    )

    # Warm-start residual pool uses 2024 ens_ewa + 2025 ens_ewa (strictly < target_day inside function)
    hist_for_unc = pd.concat(
        [
            forecasts_2024_df.loc[:, ["timestamp_de", "price_da_eur_mwh", "ens_ewa", "expert_std"]],
            eval_with_ewa.loc[:, ["timestamp_de", "price_da_eur_mwh", "ens_ewa", "expert_std"]],
        ],
        ignore_index=True,
    ).sort_values("timestamp_de").reset_index(drop=True)

    unc_2025, scenarios_2025 = compute_residual_uncertainty(
        hist_for_unc,
        eval_dates=test_dates,
        residual_window_days=int(fc_cfg["residual_window_days"]),
        n_scenarios=int(fc_cfg["n_scenarios"]),
        quantiles=tuple(fc_cfg["quantiles"]),
        random_state=int(fc_cfg["lgbm_params"]["random_state"]),
    )

    forecasts_2025 = eval_with_ewa.merge(
        unc_2025[["timestamp_de", "p10_eur_mwh", "p50_eur_mwh", "p90_eur_mwh", "confidence_score"]],
        on="timestamp_de",
    )
    fc_cols = [
        "timestamp_de",
        "date",
        "year",
        "month",
        "day_of_week",
        "hour",
        "price_da_eur_mwh",
        *MODEL_NAMES,
        "expert_std",
        "p10_eur_mwh",
        "p50_eur_mwh",
        "p90_eur_mwh",
        "confidence_score",
    ]
    forecasts_2025 = forecasts_2025.loc[:, fc_cols].sort_values("timestamp_de").reset_index(drop=True)

    daily_unc = unc_2025.groupby("date", as_index=False)[
        ["confidence_score", "p90_p10_spread_eur_mwh", "expert_std_mean_eur_mwh"]
    ].first()
    ewa_out = ewa_2025.merge(daily_unc, on="date").sort_values("date").reset_index(drop=True)

    dm_matrix = compute_dm_matrix(
        y_true=forecasts_2025["price_da_eur_mwh"].to_numpy(),
        forecasts_df=forecasts_2025.loc[:, list(MODEL_NAMES)],
        model_cols=list(MODEL_NAMES),
        norms=(1, 2),
    )

    # Metrics summary table for 2025
    metrics_rows: list[dict[str, Any]] = []
    ens_pinball = mean_pinball_loss(
        forecasts_2025["price_da_eur_mwh"].to_numpy(),
        forecasts_2025["p10_eur_mwh"].to_numpy(),
        forecasts_2025["p50_eur_mwh"].to_numpy(),
        forecasts_2025["p90_eur_mwh"].to_numpy(),
    )
    for name in MODEL_NAMES:
        m = compute_forecast_metrics(
            y_true=forecasts_2025["price_da_eur_mwh"].to_numpy(),
            y_pred=forecasts_2025[name].to_numpy(),
            y_naive=forecasts_2025["naive"].to_numpy(),
        )
        seas = _seasonal_mae(forecasts_2025, name)
        metrics_rows.append(
            {
                "model": name,
                **m,
                "pinball_band": ens_pinball if name == "ens_ewa" else float("nan"),
                "winter_mae": seas["winter"],
                "summer_mae": seas["summer"],
            }
        )

    if save_outputs:
        _atomic_write_parquet(forecasts_2025, proc_dir / "forecasts_de.parquet")
        _atomic_write_parquet(ewa_out, proc_dir / "ewa_weights_de.parquet")
        _atomic_write_parquet(dm_matrix, proc_dir / "dm_matrix_de.parquet")

    return {
        "oos_lock_sha256": lock_digest,
        "forecasts_2025": forecasts_2025,
        "ewa_weights_2025": ewa_out,
        "dm_matrix": dm_matrix,
        "metrics_2025": pd.DataFrame(metrics_rows),
        "scenarios_2025": scenarios_2025,
        "pinball_ens_ewa_band": ens_pinball,
    }
