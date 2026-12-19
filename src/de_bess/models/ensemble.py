"""Ensemble weighting, residual uncertainty, 20-scenario generation & EFP evaluation."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import stats

_HOURS_PER_DAY = 24
# Standard normal 90th percentile used to align std onto an 80% [P10, P90] width scale
_Z_90 = float(stats.norm.ppf(0.90))
_DEFAULT_CONFIDENCE_SCALE_EUR_MWH = 40.0

MODEL_NAMES: tuple[str, ...] = (
    "naive",
    "lear_vanilla",
    "lear_short",
    "lear_long",
    "lgbm",
    "ens_equal",
    "ens_ewa",
)

# Heterogeneous split-physical experts combined by ens_equal and ens_ewa
EXPERT_MODELS: tuple[str, ...] = ("lear_short", "lear_long", "lgbm")


def _normalize_dates(dates: Sequence[pd.Timestamp] | Sequence[str]) -> pd.DatetimeIndex:
    norm = [
        t.tz_localize(None).normalize() if getattr(t, "tzinfo", None) is not None else pd.Timestamp(t).normalize()
        for t in dates
    ]
    return pd.DatetimeIndex(sorted(set(norm)))


def predict_weekly_naive(
    panel: pd.DataFrame,
    target_dates: Sequence[pd.Timestamp] | Sequence[str],
    price_col: str = "price_da_eur_mwh",
) -> pd.DataFrame:
    """Standard Lago et al. (2021) weekly naive baseline: Tue-Fri D-1, Sat-Mon D-7."""
    if "timestamp_de" not in panel.columns or price_col not in panel.columns:
        raise ValueError(f"panel must contain 'timestamp_de' and {price_col!r}.")

    ts = pd.to_datetime(panel["timestamp_de"])
    if ts.dt.tz is not None:
        ts = ts.dt.tz_localize(None)
    price_series = pd.Series(panel[price_col].to_numpy(dtype=np.float64), index=ts).sort_index()
    if price_series.index.duplicated().any():
        raise ValueError("panel contains duplicate timestamps.")

    norm_targets = _normalize_dates(target_dates)
    rows: list[pd.DataFrame] = []
    for target_day in norm_targets:
        # Monday=0, Saturday=5, Sunday=6 -> lag 7 days; Tue-Fri (1..4) -> lag 1 day
        lag_days = 7 if int(target_day.day_of_week) in (0, 5, 6) else 1
        hrs = pd.date_range(target_day, periods=_HOURS_PER_DAY, freq="h")
        lag_hrs = hrs - pd.Timedelta(days=lag_days)
        missing = lag_hrs.difference(price_series.index)
        if len(missing) > 0:
            raise KeyError(
                f"Missing lag prices for naive forecast on {target_day.date()} (lag={lag_days}d)."
            )
        rows.append(
            pd.DataFrame(
                {
                    "timestamp_de": hrs,
                    "naive": price_series.loc[lag_hrs].to_numpy(dtype=np.float64),
                }
            )
        )
    return pd.concat(rows, ignore_index=True).sort_values("timestamp_de").reset_index(drop=True)


def compute_online_ewa_weights(
    forecasts_df: pd.DataFrame,
    eval_dates: Sequence[pd.Timestamp] | Sequence[str],
    experts: Sequence[str] = EXPERT_MODELS,
    price_col: str = "price_da_eur_mwh",
    eta: float = 0.1,
    window_days: int = 30,
    shrinkage: float = 0.15,
) -> pd.DataFrame:
    """Compute strictly causal Online EWA weights using trailing ``<= D-1`` daily MAE."""
    if eta < 0.0:
        raise ValueError(f"eta must be >= 0, got {eta}")
    if window_days < 1:
        raise ValueError(f"window_days must be >= 1, got {window_days}")
    if not (0.0 <= shrinkage <= 1.0):
        raise ValueError(f"shrinkage must be in [0, 1], got {shrinkage}")

    expert_list = list(experts)
    k = len(expert_list)
    if k < 2:
        raise ValueError("EWA requires at least 2 experts.")

    required = ["timestamp_de", price_col, *expert_list]
    missing = [c for c in required if c not in forecasts_df.columns]
    if missing:
        raise ValueError(f"forecasts_df missing required columns: {missing}")

    work = forecasts_df.loc[:, required].copy()
    ts = pd.to_datetime(work["timestamp_de"])
    if ts.dt.tz is not None:
        ts = ts.dt.tz_localize(None)
    work["timestamp_de"] = ts
    work = work.sort_values("timestamp_de").reset_index(drop=True)
    if work["timestamp_de"].duplicated().any():
        raise ValueError("forecasts_df contains duplicate timestamps.")
    work["day"] = work["timestamp_de"].dt.normalize()
    for exp in expert_list:
        work[f"__abs_{exp}"] = np.abs(work[price_col].to_numpy(dtype=np.float64) - work[exp].to_numpy(dtype=np.float64))

    daily_abs_cols = [f"__abs_{exp}" for exp in expert_list]
    daily_counts = work.groupby("day").size()
    if (daily_counts != _HOURS_PER_DAY).any():
        bad = daily_counts[daily_counts != _HOURS_PER_DAY].index[:3].tolist()
        raise ValueError(f"Every day in forecasts_df must have 24 hours; bad sample: {bad}")
    expected_hours = np.tile(np.arange(_HOURS_PER_DAY), len(daily_counts))
    if not np.array_equal(work["timestamp_de"].dt.hour.to_numpy(), expected_hours):
        raise ValueError("Hourly rows within each day in forecasts_df must span 0..23 in order.")
    daily_mae = work.groupby("day")[daily_abs_cols].mean().sort_index()
    daily_mae.columns = expert_list

    equal_w = np.full(k, 1.0 / k, dtype=np.float64)
    norm_eval = _normalize_dates(eval_dates)
    records: list[dict[str, object]] = []

    for target_day in norm_eval:
        # Strictly prior days (< target_day)
        prior = daily_mae.loc[daily_mae.index < target_day].tail(window_days)
        if prior.empty:
            weights = equal_w.copy()
            roll_mae = np.zeros(k, dtype=np.float64)
        else:
            roll_mae = prior.to_numpy(dtype=np.float64).mean(axis=0)
            shifted = roll_mae - float(np.min(roll_mae))
            raw = np.exp(-eta * shifted)
            probs = raw / float(np.sum(raw))
            weights = (1.0 - shrinkage) * probs + shrinkage * equal_w
            # Exact normalization guard against floating-point drift
            weights = weights / float(np.sum(weights))

        rec: dict[str, object] = {"date": target_day.strftime("%Y-%m-%d")}
        for idx, exp in enumerate(expert_list):
            rec[f"w_{exp}"] = float(weights[idx])
        for idx, exp in enumerate(expert_list):
            rec[f"rolling_mae_{exp}"] = float(roll_mae[idx])
        records.append(rec)

    return pd.DataFrame(records)


def compute_confidence_score(
    p90_p10_spread_eur_mwh: float,
    expert_std_mean_eur_mwh: float,
    scale_eur_mwh: float = _DEFAULT_CONFIDENCE_SCALE_EUR_MWH,
) -> float:
    """Bounded ``[0, 100]`` causal confidence score combining residual width and expert spread.

    Maps both inputs to a common 80% interval-width scale (EUR/MWh):
      ``w_comb = 0.5 * (P90 - P10) + 0.5 * (2 * z_0.90 * expert_std)``
      ``score = 100 / (1 + max(0, w_comb) / scale_eur_mwh)``
    """
    if scale_eur_mwh <= 0.0:
        raise ValueError("scale_eur_mwh must be positive.")
    spread = max(0.0, float(p90_p10_spread_eur_mwh))
    disagree_width = 2.0 * _Z_90 * max(0.0, float(expert_std_mean_eur_mwh))
    combined = 0.5 * spread + 0.5 * disagree_width
    return float(np.clip(100.0 / (1.0 + combined / scale_eur_mwh), 0.0, 100.0))


def _stable_day_seed(random_state: int, target_date: str) -> int:
    digest = hashlib.sha256(f"{int(random_state)}:{target_date}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


def generate_day_scenarios(
    point_forecast_24h: np.ndarray,
    residuals_24h: np.ndarray,
    target_date: pd.Timestamp | str,
    n_scenarios: int = 20,
    random_state: int = 42,
) -> np.ndarray:
    """Sample ``n_scenarios`` complete 24h residual vectors preserving intraday correlation."""
    point = np.asarray(point_forecast_24h, dtype=np.float64)
    resid = np.asarray(residuals_24h, dtype=np.float64)
    if point.shape != (_HOURS_PER_DAY,):
        raise ValueError(f"point_forecast_24h must have shape (24,), got {point.shape}")
    if resid.ndim != 2 or resid.shape[1] != _HOURS_PER_DAY or resid.shape[0] < 1:
        raise ValueError(f"residuals_24h must have shape (n >= 1, 24), got {resid.shape}")
    if n_scenarios < 1:
        raise ValueError(f"n_scenarios must be >= 1, got {n_scenarios}")

    date_key = pd.Timestamp(target_date).strftime("%Y-%m-%d")
    rng = np.random.default_rng(_stable_day_seed(random_state, date_key))
    replace = resid.shape[0] < n_scenarios
    idx = rng.choice(resid.shape[0], size=n_scenarios, replace=replace)
    return point[None, :] + resid[idx, :]


def compute_residual_uncertainty(
    history_df: pd.DataFrame,
    eval_dates: Sequence[pd.Timestamp] | Sequence[str],
    forecast_col: str = "ens_ewa",
    price_col: str = "price_da_eur_mwh",
    expert_std_col: str = "expert_std",
    residual_window_days: int = 60,
    n_scenarios: int = 20,
    quantiles: Sequence[float] = (0.10, 0.50, 0.90),
    random_state: int = 42,
    scale_eur_mwh: float = _DEFAULT_CONFIDENCE_SCALE_EUR_MWH,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Compute strictly causal ``<= D-1`` [P10, P50, P90], Confidence Score & 20-scenario pool."""
    q_list = [float(q) for q in quantiles]
    if q_list != [0.10, 0.50, 0.90]:
        raise ValueError(f"Expected strictly ordered quantiles (0.10, 0.50, 0.90), got {quantiles!r}")

    required = ["timestamp_de", price_col, forecast_col, expert_std_col]
    missing = [c for c in required if c not in history_df.columns]
    if missing:
        raise ValueError(f"history_df missing required columns: {missing}")

    work = history_df.loc[:, required].copy()
    ts = pd.to_datetime(work["timestamp_de"])
    if ts.dt.tz is not None:
        ts = ts.dt.tz_localize(None)
    work["timestamp_de"] = ts
    work["day"] = ts.dt.normalize()
    work["hour"] = ts.dt.hour
    work = work.sort_values("timestamp_de").reset_index(drop=True)
    if work["timestamp_de"].duplicated().any():
        raise ValueError("history_df contains duplicate timestamps.")

    counts = work.groupby("day").size()
    if (counts != _HOURS_PER_DAY).any():
        bad = counts[counts != _HOURS_PER_DAY].index[:3].tolist()
        raise ValueError(f"Every day in history_df must have 24 hourly rows; bad sample: {bad}")
    expected_hours = np.tile(np.arange(_HOURS_PER_DAY), len(counts))
    if not np.array_equal(work["hour"].to_numpy(), expected_hours):
        raise ValueError("Hourly rows within each day in history_df must span 0..23 in order.")

    unique_days = pd.DatetimeIndex(sorted(work["day"].unique()))
    n_days = len(unique_days)
    y_mat = work[price_col].to_numpy(dtype=np.float64).reshape(n_days, _HOURS_PER_DAY)
    f_mat = work[forecast_col].to_numpy(dtype=np.float64).reshape(n_days, _HOURS_PER_DAY)
    std_mat = work[expert_std_col].to_numpy(dtype=np.float64).reshape(n_days, _HOURS_PER_DAY)
    resid_mat = y_mat - f_mat
    day_to_idx = {d: i for i, d in enumerate(unique_days)}

    norm_eval = _normalize_dates(eval_dates)
    rows: list[pd.DataFrame] = []
    scenarios: dict[str, np.ndarray] = {}

    for target_day in norm_eval:
        if target_day not in day_to_idx:
            raise KeyError(f"Target date {target_day.date()} missing from history_df.")
        pos = day_to_idx[target_day]
        # Strictly prior days (< pos) -> zero leakage from target day's realized price
        start = max(0, pos - residual_window_days)
        if pos <= start:
            raise ValueError(f"Target date {target_day.date()} lacks prior residual history.")
        hist_resid = resid_mat[start:pos, :]
        point = f_mat[pos, :]
        q_vals = np.quantile(hist_resid, q_list, axis=0)
        p10 = point + q_vals[0]
        p50 = point + q_vals[1]
        p90 = point + q_vals[2]
        spread_mean = float(np.mean(p90 - p10))
        expert_std_mean = float(np.mean(std_mat[pos, :]))
        conf = compute_confidence_score(spread_mean, expert_std_mean, scale_eur_mwh=scale_eur_mwh)

        date_key = target_day.strftime("%Y-%m-%d")
        scenarios[date_key] = generate_day_scenarios(
            point_forecast_24h=point,
            residuals_24h=hist_resid,
            target_date=date_key,
            n_scenarios=n_scenarios,
            random_state=random_state,
        )
        hrs = pd.date_range(target_day, periods=_HOURS_PER_DAY, freq="h")
        rows.append(
            pd.DataFrame(
                {
                    "timestamp_de": hrs,
                    "date": date_key,
                    "p10_eur_mwh": p10,
                    "p50_eur_mwh": p50,
                    "p90_eur_mwh": p90,
                    "confidence_score": np.full(_HOURS_PER_DAY, conf, dtype=np.float64),
                    "p90_p10_spread_eur_mwh": np.full(_HOURS_PER_DAY, spread_mean, dtype=np.float64),
                    "expert_std_mean_eur_mwh": np.full(_HOURS_PER_DAY, expert_std_mean, dtype=np.float64),
                }
            )
        )

    out_df = pd.concat(rows, ignore_index=True).sort_values("timestamp_de").reset_index(drop=True)
    return out_df, scenarios


def build_scenario_pool(
    forecasts_2024: pd.DataFrame,
    forecasts_2025: pd.DataFrame,
    residual_window_days: int = 60,
    n_scenarios: int = 20,
    random_state: int = 42,
) -> dict[str, np.ndarray]:
    """Build warm-started 2025 daily 20-scenario pools using late-2024 ``<= D-1`` residuals."""
    cols = ["timestamp_de", "price_da_eur_mwh", "ens_ewa", "expert_std"]
    combined = pd.concat(
        [forecasts_2024.loc[:, cols], forecasts_2025.loc[:, cols]],
        ignore_index=True,
    )
    eval_dates = _normalize_dates(pd.to_datetime(forecasts_2025["timestamp_de"]).dt.normalize().tolist())
    _, scenarios = compute_residual_uncertainty(
        combined,
        eval_dates=eval_dates,
        residual_window_days=residual_window_days,
        n_scenarios=n_scenarios,
        random_state=random_state,
    )
    return scenarios


def pinball_loss(y_true: np.ndarray, q_pred: np.ndarray, quantile: float) -> float:
    """Mean pinball (quantile) loss at ``quantile`` in ``(0, 1)``."""
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")
    err = np.asarray(y_true, dtype=np.float64) - np.asarray(q_pred, dtype=np.float64)
    return float(np.mean(np.maximum(quantile * err, (quantile - 1.0) * err)))


def mean_pinball_loss(
    y_true: np.ndarray,
    p10: np.ndarray,
    p50: np.ndarray,
    p90: np.ndarray,
) -> float:
    """Mean pinball loss averaged across ``[P10, P50, P90]``."""
    return float(
        (pinball_loss(y_true, p10, 0.10) + pinball_loss(y_true, p50, 0.50) + pinball_loss(y_true, p90, 0.90))
        / 3.0
    )


def compute_smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> float:
    """Symmetric MAPE (%) — reported strictly to illustrate near-zero/negative-price distortion."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    denom = np.abs(yt) + np.abs(yp)
    safe = np.where(denom > eps, denom, 1.0)
    vals = np.where(denom > eps, 200.0 * np.abs(yt - yp) / safe, 0.0)
    return float(np.mean(vals))


def compute_forecast_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_naive: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute hourly MAE, RMSE, optional rMAE, daily Spread MAE, q50 pinball, and sMAPE."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_pred={yp.shape}")
    if yt.size % _HOURS_PER_DAY != 0:
        raise ValueError(f"Hourly vector length must be a multiple of 24, got {yt.size}")

    err = yt - yp
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    yt_d = yt.reshape(-1, _HOURS_PER_DAY)
    yp_d = yp.reshape(-1, _HOURS_PER_DAY)
    true_spread = np.max(yt_d, axis=1) - np.min(yt_d, axis=1)
    pred_spread = np.max(yp_d, axis=1) - np.min(yp_d, axis=1)
    spread_mae = float(np.mean(np.abs(true_spread - pred_spread)))
    out = {
        "mae": mae,
        "rmse": rmse,
        "spread_mae": spread_mae,
        "pinball_q50": 0.5 * mae,
        "smape_pct": compute_smape(yt, yp),
    }
    if y_naive is not None:
        yn = np.asarray(y_naive, dtype=np.float64)
        naive_mae = float(np.mean(np.abs(yt - yn)))
        if naive_mae <= 0.0:
            raise ValueError("Naive MAE must be positive to compute rMAE.")
        out["rmae"] = mae / naive_mae
    return out


def multivariate_dm_test(
    p_real: np.ndarray,
    p_pred_1: np.ndarray,
    p_pred_2: np.ndarray,
    norm: int = 1,
) -> tuple[float, float]:
    """One-sided multivariate Diebold-Mariano test across 24h daily loss differentials.

    Follows the mathematical specification in Lago et al. (2021):
      - ``d_t = mean_h(loss(e1_{t,h})) - mean_h(loss(e2_{t,h}))``
      - ``DM = mean(d) / sqrt(var(d, ddof=0) / N)``
      - ``H1``: ``p_pred_2`` is significantly more accurate than ``p_pred_1``.
      - Returns ``(dm_stat, p_value)``.
    """
    real = np.asarray(p_real, dtype=np.float64)
    f1 = np.asarray(p_pred_1, dtype=np.float64)
    f2 = np.asarray(p_pred_2, dtype=np.float64)
    if real.shape != f1.shape or real.shape != f2.shape:
        raise ValueError(f"Shape mismatch: real={real.shape}, f1={f1.shape}, f2={f2.shape}")
    if real.ndim != 2 or real.shape[1] < 2:
        raise ValueError(f"Expected 2D array (n_days, n_hours>=2), got {real.shape}")
    if norm not in (1, 2):
        raise ValueError(f"norm must be 1 or 2, got {norm}")

    e1 = real - f1
    e2 = real - f2
    if norm == 1:
        diff = np.mean(np.abs(e1), axis=1) - np.mean(np.abs(e2), axis=1)
    else:
        diff = np.mean(e1 ** 2, axis=1) - np.mean(e2 ** 2, axis=1)

    n_days = diff.size
    mean_d = float(np.mean(diff))
    var_d = float(np.var(diff, ddof=0))
    if var_d == 0.0:
        if mean_d == 0.0:
            return 0.0, 1.0
        if mean_d > 0.0:
            return float("inf"), 0.0
        return float("-inf"), 1.0

    dm_stat = mean_d / float(np.sqrt(var_d / n_days))
    p_value = float(stats.norm.sf(dm_stat))
    return float(dm_stat), p_value


def compute_dm_matrix(
    y_true: np.ndarray,
    forecasts_df: pd.DataFrame,
    model_cols: Sequence[str] | None = None,
    norms: Sequence[int] = (1, 2),
) -> pd.DataFrame:
    """Compute tidy pairwise multivariate DM matrix (``H1``: ``model_col`` beats ``model_row``)."""
    cols = list(model_cols) if model_cols is not None else list(forecasts_df.columns)
    yt = np.asarray(y_true, dtype=np.float64)
    if yt.size % _HOURS_PER_DAY != 0:
        raise ValueError(f"Hourly vector length must be a multiple of 24, got {yt.size}")
    real_2d = yt.reshape(-1, _HOURS_PER_DAY)

    records: list[dict[str, object]] = []
    for norm in norms:
        for m_row in cols:
            f1 = forecasts_df[m_row].to_numpy(dtype=np.float64).reshape(-1, _HOURS_PER_DAY)
            for m_col in cols:
                if m_row == m_col:
                    dm_stat, p_val = 0.0, 1.0
                else:
                    f2 = forecasts_df[m_col].to_numpy(dtype=np.float64).reshape(-1, _HOURS_PER_DAY)
                    dm_stat, p_val = multivariate_dm_test(real_2d, f1, f2, norm=int(norm))
                records.append(
                    {
                        "model_row": m_row,
                        "model_col": m_col,
                        "norm": int(norm),
                        "dm_stat": float(dm_stat),
                        "p_value": float(p_val),
                    }
                )
    return pd.DataFrame(records)
