"""MLForecast + LightGBM cross-hour global day-ahead price forecasting model.

All features are strictly causal at the D-1 12:00 CET SDAC gate closure:
  - Day-D ENTSO-E DA fundamentals (load_forecast_mw, solar_mw, wind_onshore_mw,
    wind_offshore_mw, residual_load_mw, residual_load_ramp_mw)
  - Calendar features via MLForecast date_features (hour, dayofweek, month)
  - Price lags at D-1, D-2, D-7 same hour (lags=[24, 48, 168])
  - Prior-day intraday spread (price_spread_lag1d = max(P_{D-1}) - min(P_{D-1}))
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from mlforecast import MLForecast

_HOURS_PER_DAY = 24
_UNIQUE_ID = "DE_LU"
_PRICE_LAGS_HOURS = (24, 48, 168)
_HISTORY_BUFFER_DAYS = 14

LGBM_EXOG_COLS: tuple[str, ...] = (
    "load_forecast_mw",
    "solar_mw",
    "wind_onshore_mw",
    "wind_offshore_mw",
    "residual_load_mw",
    "residual_load_ramp_mw",
    "price_spread_lag1d",
)


def _prepare_mlf_frame(panel: pd.DataFrame) -> pd.DataFrame:
    """Validate hourly panel and attach strictly causal ``price_spread_lag1d``."""
    required = [
        "timestamp_de",
        "price_da_eur_mwh",
        "load_forecast_mw",
        "solar_mw",
        "wind_onshore_mw",
        "wind_offshore_mw",
        "residual_load_mw",
        "residual_load_ramp_mw",
    ]
    missing = [c for c in required if c not in panel.columns]
    if missing:
        raise ValueError(f"panel missing required columns: {missing}")

    work = panel.loc[:, required].copy()
    ts = pd.to_datetime(work["timestamp_de"])
    if ts.dt.tz is not None:
        ts = ts.dt.tz_localize(None)
    work["timestamp_de"] = ts
    work = work.sort_values("timestamp_de").reset_index(drop=True)

    if work["timestamp_de"].duplicated().any():
        raise ValueError("panel contains duplicate timestamps.")
    if work[required[1:]].isna().any().any():
        raise ValueError("panel contains NaN values in required columns.")

    day_key = work["timestamp_de"].dt.normalize()
    daily_spread = work.groupby(day_key)["price_da_eur_mwh"].agg(lambda s: float(s.max() - s.min()))
    spread_lag1d = daily_spread.shift(1)
    work["price_spread_lag1d"] = day_key.map(spread_lag1d).to_numpy(dtype=np.float64)

    out = pd.DataFrame(
        {
            "unique_id": _UNIQUE_ID,
            "ds": work["timestamp_de"],
            "y": work["price_da_eur_mwh"].to_numpy(dtype=np.float64),
        }
    )
    for col in LGBM_EXOG_COLS:
        out[col] = work[col].to_numpy(dtype=np.float64)
    return out


def _build_lgbm_model(lgbm_params: Mapping[str, Any], n_jobs: int = 1) -> LGBMRegressor:
    params: dict[str, Any] = dict(lgbm_params)
    params.setdefault("verbosity", -1)
    params.setdefault("deterministic", True)
    params.setdefault("force_col_wise", True)
    params["n_jobs"] = int(n_jobs)
    return LGBMRegressor(**params)


def forecast_lgbm_rolling(
    panel: pd.DataFrame,
    target_dates: Sequence[pd.Timestamp],
    lgbm_params: Mapping[str, Any],
    retrain_days: int = 7,
    n_jobs: int = 1,
) -> pd.DataFrame:
    """Fit ``MLForecast + LightGBM`` weekly and forecast 24h ahead with zero day-D leakage."""
    if retrain_days < 1:
        raise ValueError(f"retrain_days must be >= 1, got {retrain_days}")

    mlf_df = _prepare_mlf_frame(panel)
    day_series = mlf_df["ds"].dt.normalize()
    first_valid_day = day_series.min() + pd.Timedelta(days=7)

    norm_targets = pd.DatetimeIndex(
        sorted(
            {
                t.tz_localize(None).normalize() if getattr(t, "tzinfo", None) is not None else pd.Timestamp(t).normalize()
                for t in target_dates
            }
        )
    )
    if len(norm_targets) == 0:
        raise ValueError("target_dates must not be empty.")

    # Pre-index day -> row slice guard via boolean masks on ds
    rows: list[pd.DataFrame] = []
    current_anchor: pd.Timestamp | None = None
    mlf: MLForecast | None = None

    for target_day in norm_targets:
        if target_day < first_valid_day:
            raise ValueError(
                f"Target date {target_day.date()} lacks required 7-day history (earliest={first_valid_day.date()})."
            )

        day_start = target_day
        day_end = target_day + pd.Timedelta(hours=23)
        x_future = mlf_df.loc[
            (mlf_df["ds"] >= day_start) & (mlf_df["ds"] <= day_end),
            ["unique_id", "ds", *LGBM_EXOG_COLS],
        ].copy()
        if len(x_future) != _HOURS_PER_DAY:
            raise ValueError(f"Expected 24 hourly rows for {target_day.date()}, got {len(x_future)}.")
        if x_future[list(LGBM_EXOG_COLS)].isna().any().any():
            raise ValueError(f"NaN exogenous features detected for {target_day.date()}.")

        # Retrain strictly on history <= anchor - 1h whenever weekly block rotates
        if (
            mlf is None
            or current_anchor is None
            or (target_day - current_anchor).days >= retrain_days
            or target_day < current_anchor
        ):
            current_anchor = target_day
            train_df = mlf_df.loc[
                (mlf_df["ds"] >= first_valid_day) & (mlf_df["ds"] < current_anchor)
            ].copy()
            if len(train_df) < _HOURS_PER_DAY * 14:
                raise ValueError(
                    f"Insufficient training rows ({len(train_df)}) prior to {current_anchor.date()}."
                )
            mlf = MLForecast(
                models={"lgbm": _build_lgbm_model(lgbm_params, n_jobs=n_jobs)},
                freq="h",
                lags=list(_PRICE_LAGS_HOURS),
                date_features=["hour", "dayofweek", "month"],
                num_threads=1,
            )
            mlf.fit(
                train_df,
                id_col="unique_id",
                time_col="ds",
                target_col="y",
                static_features=[],
                dropna=True,
            )

        # Feed strictly causal history <= D-1 23:00 (target day D prices are completely absent)
        hist_start = target_day - pd.Timedelta(days=_HISTORY_BUFFER_DAYS)
        new_df = mlf_df.loc[
            (mlf_df["ds"] >= hist_start) & (mlf_df["ds"] < day_start)
        ].copy()
        if len(new_df) < _HOURS_PER_DAY * 8:
            raise ValueError(
                f"Insufficient lag history ({len(new_df)} rows) immediately before {target_day.date()}."
            )

        preds = mlf.predict(h=_HOURS_PER_DAY, new_df=new_df, X_df=x_future)
        vals = preds["lgbm"].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            raise ValueError(f"Non-finite LightGBM predictions on {target_day.date()}.")
        rows.append(
            pd.DataFrame(
                {
                    "timestamp_de": preds["ds"].to_numpy(),
                    "lgbm": vals,
                }
            )
        )

    out = pd.concat(rows, ignore_index=True).sort_values("timestamp_de").reset_index(drop=True)
    return out
