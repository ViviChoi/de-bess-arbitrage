"""Cleaning, DST alignment, physical validation, and EEG §51 audit for DE_LU 2023-2025."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from de_bess.config import load_config, resolve_within_repo
from de_bess.data.entsoe_client import ENTSOEIngestor, write_parquet_atomic

logger = logging.getLogger(__name__)

EXPECTED_PANEL_ROWS = 26_304
EXPECTED_Q4_15M_ROWS = 8_836
_BASE_VALUE_COLS = (
    "price_da_eur_mwh",
    "load_forecast_mw",
    "solar_mw",
    "wind_onshore_mw",
    "wind_offshore_mw",
)
_PANEL_COLUMNS = (
    "timestamp_de",
    "date",
    "year",
    "month",
    "day_of_week",
    "hour",
    "dst_flag",
    "da_resolution",
    "short_gap_interp",
    "long_gap_flag",
    "gap_flag",
    "data_source",
    "price_da_eur_mwh",
    "load_forecast_mw",
    "solar_mw",
    "wind_onshore_mw",
    "wind_offshore_mw",
    "wind_total_mw",
    "ren_total_mw",
    "residual_load_mw",
    "residual_load_ramp_mw",
)
_Q4_COLUMNS = (
    "timestamp_utc",
    "timestamp_de",
    "date",
    "hour",
    "quarter",
    "is_dst_fallback_second_hour",
    "price_da_15m_eur_mwh",
)


def _find_nan_runs(is_na: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive ``(start, end)`` index spans of contiguous ``True`` entries."""
    runs: list[tuple[int, int]] = []
    n = len(is_na)
    i = 0
    while i < n:
        if not is_na[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and is_na[j + 1]:
            j += 1
        runs.append((i, j))
        i = j + 1
    return runs


def _fill_series_gaps(
    values: np.ndarray,
    timestamps_utc: pd.DatetimeIndex,
    tz: str,
    column: str,
    short_gap_limit: int,
    lag_week_steps: int = 168,
    lag_day_steps: int = 24,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Classify and fill NaN runs without leaving any NaNs.

    - Interior gaps with length ``<= short_gap_limit`` are linearly interpolated and flagged
      ``short_gap_interp``.
    - Gaps longer than ``short_gap_limit`` (or boundary gaps) are logged, flagged
      ``long_gap_flag``, and filled causally (D-7 same hour -> D-1 same hour -> prior finite
      value -> subsequent finite value only if no prior finite value exists).
    """
    arr = values.astype("float64", copy=True)
    n = len(arr)
    short_mask = np.zeros(n, dtype=bool)
    long_mask = np.zeros(n, dtype=bool)
    events: list[dict[str, Any]] = []

    runs = _find_nan_runs(np.isnan(arr))
    for start_idx, end_idx in runs:
        run_len = end_idx - start_idx + 1
        is_interior = start_idx > 0 and end_idx < n - 1
        if is_interior and run_len <= short_gap_limit:
            left_val = arr[start_idx - 1]
            right_val = arr[end_idx + 1]
            for offset in range(1, run_len + 1):
                frac = offset / (run_len + 1)
                arr[start_idx + offset - 1] = left_val + frac * (right_val - left_val)
            short_mask[start_idx : end_idx + 1] = True
            start_utc = timestamps_utc[start_idx]
            end_utc = timestamps_utc[end_idx]
            events.append(
                {
                    "column": column,
                    "start_utc": start_utc.isoformat(),
                    "end_utc": end_utc.isoformat(),
                    "start_de": start_utc.tz_convert(tz).tz_localize(None).isoformat(),
                    "end_de": end_utc.tz_convert(tz).tz_localize(None).isoformat(),
                    "steps": int(run_len),
                    "fill_method": "linear_interp",
                    "is_interior": True,
                    "kind": "short",
                }
            )
            continue

        methods_used: set[str] = set()
        for pos in range(start_idx, end_idx + 1):
            if pos >= lag_week_steps and np.isfinite(arr[pos - lag_week_steps]):
                arr[pos] = arr[pos - lag_week_steps]
                methods_used.add("causal_d7")
            elif pos >= lag_day_steps and np.isfinite(arr[pos - lag_day_steps]):
                arr[pos] = arr[pos - lag_day_steps]
                methods_used.add("causal_d1")
            elif pos > 0 and np.isfinite(arr[pos - 1]):
                arr[pos] = arr[pos - 1]
                methods_used.add("causal_ffill")
            else:
                # Boundary leading NaN only: use first future finite observation
                future_finite = np.flatnonzero(np.isfinite(arr[pos + 1 :]))
                if len(future_finite) == 0:
                    raise ValueError(f"Column {column!r} has no finite values to fill gap.")
                arr[pos] = arr[pos + 1 + int(future_finite[0])]
                methods_used.add("boundary_bfill")

        long_mask[start_idx : end_idx + 1] = True
        start_utc = timestamps_utc[start_idx]
        end_utc = timestamps_utc[end_idx]
        event = {
            "column": column,
            "start_utc": start_utc.isoformat(),
            "end_utc": end_utc.isoformat(),
            "start_de": start_utc.tz_convert(tz).tz_localize(None).isoformat(),
            "end_de": end_utc.tz_convert(tz).tz_localize(None).isoformat(),
            "steps": int(run_len),
            "fill_method": ",".join(sorted(methods_used)),
            "is_interior": bool(is_interior),
            "kind": "long",
        }
        events.append(event)
        logger.warning(
            "Long/boundary gap in %s: %s..%s (%s, %d steps, fill=%s)",
            column,
            event["start_de"],
            event["end_de"],
            tz,
            run_len,
            event["fill_method"],
        )

    return arr, short_mask, long_mask, events


def _resample_to_utc_hourly(
    df: pd.DataFrame,
    value_cols: list[str],
    utc_hourly_grid: pd.DatetimeIndex,
    subhourly_from_utc: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.Series, int]:
    """Aggregate native UTC series (60min or 15min) onto an exact UTC hourly grid."""
    work = df.copy()
    if work.index.tz is None:
        raise ValueError("Input raw series index must be timezone-aware UTC.")
    work.index = work.index.tz_convert("UTC")
    work = work.loc[(work.index >= utc_hourly_grid[0]) & (work.index < utc_hourly_grid[-1] + pd.Timedelta(hours=1))]

    hour_bucket = work.index.floor("h")
    # Count partial quarter-hours where 15-min series has 1..3 observations instead of 4
    counts = work.groupby(hour_bucket)[value_cols[0]].count()
    if subhourly_from_utc is not None:
        sub_counts = counts.loc[counts.index >= subhourly_from_utc]
        partial_hours = int(((sub_counts > 0) & (sub_counts < 4)).sum())
    else:
        is_subhourly = int((counts > 1).sum()) > 0
        partial_hours = int(((counts > 0) & (counts < 4)).sum()) if is_subhourly else 0

    agg = work.groupby(hour_bucket, sort=True)[value_cols].mean().reindex(utc_hourly_grid)
    if "data_source" in work.columns:
        src = (
            work.assign(_fb=(work["data_source"].astype(str) == "smard_fallback").astype(int))
            .groupby(hour_bucket, sort=True)["_fb"]
            .max()
            .reindex(utc_hourly_grid)
            .fillna(0)
            .map(lambda v: "smard_fallback" if int(v) == 1 else "entsoe")
        )
    else:
        src = pd.Series("entsoe", index=utc_hourly_grid, dtype="object")
    return agg, src, partial_hours


def validate_physical_bounds(
    panel: pd.DataFrame,
    bounds: dict[str, float],
    q4_15m: pd.DataFrame | None = None,
) -> None:
    """Validate physical domain bounds and zero-NaN integrity on processed tables."""
    if panel.isna().any().any():
        bad_cols = {k: int(v) for k, v in panel.isna().sum().items() if int(v) > 0}
        raise ValueError(f"Panel contains NaN values: {bad_cols}")

    numeric_panel_cols = (
        "price_da_eur_mwh",
        "load_forecast_mw",
        "solar_mw",
        "wind_onshore_mw",
        "wind_offshore_mw",
        "wind_total_mw",
        "ren_total_mw",
        "residual_load_mw",
        "residual_load_ramp_mw",
    )
    for col in numeric_panel_cols:
        if col in panel.columns and not np.all(np.isfinite(panel[col].to_numpy(dtype="float64"))):
            raise ValueError(f"{col} contains non-finite values.")

    p_min = float(bounds["price_min_eur_mwh"])
    p_max = float(bounds["price_max_eur_mwh"])
    load_min = float(bounds["load_min_mw"])
    gen_min = float(bounds["gen_min_mw"])

    prices = panel["price_da_eur_mwh"]
    if (prices < p_min).any() or (prices > p_max).any():
        raise ValueError(
            f"price_da_eur_mwh out of bounds [{p_min}, {p_max}]: "
            f"min={float(prices.min())}, max={float(prices.max())}"
        )
    load = panel["load_forecast_mw"]
    if (load <= load_min).any():
        raise ValueError(
            f"load_forecast_mw must be > {load_min}: min={float(load.min())}"
        )
    for col in ("solar_mw", "wind_onshore_mw", "wind_offshore_mw"):
        s = panel[col]
        if (s < gen_min).any():
            raise ValueError(f"{col} must be >= {gen_min}: min={float(s.min())}")

    if q4_15m is not None:
        if q4_15m.isna().any().any():
            raise ValueError("Q4 2025 15-min table contains NaN values.")
        qp = q4_15m["price_da_15m_eur_mwh"]
        if not np.all(np.isfinite(qp.to_numpy(dtype="float64"))):
            raise ValueError("price_da_15m_eur_mwh contains non-finite values.")
        if (qp < p_min).any() or (qp > p_max).any():
            raise ValueError(
                f"price_da_15m_eur_mwh out of bounds [{p_min}, {p_max}]: "
                f"min={float(qp.min())}, max={float(qp.max())}"
            )


def _build_q4_15m(
    da_raw: pd.DataFrame,
    cutover_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    tz: str,
    short_gap_hours: int,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build exact 8,836-row Q4 2025 native 15-min DA price table with DST flags."""
    expected_15m = pd.date_range(
        cutover_utc,
        end_utc - pd.Timedelta(minutes=15),
        freq="15min",
        tz="UTC",
    )
    da_utc = da_raw.copy()
    da_utc.index = da_utc.index.tz_convert("UTC")
    da_q4 = da_utc.reindex(expected_15m)["price_da_eur_mwh"].to_numpy(dtype="float64")
    raw_missing = int(np.isnan(da_q4).sum())
    filled, short_m, long_m, q4_events = _fill_series_gaps(
        da_q4,
        expected_15m,
        tz=tz,
        column="price_da_15m_eur_mwh",
        short_gap_limit=short_gap_hours * 4,
        lag_week_steps=168 * 4,
        lag_day_steps=24 * 4,
    )

    ts_de = expected_15m.tz_convert(tz).tz_localize(None)
    # Exact repeated local timestamps occur solely on the second 02:00 hour of DST fall-back.
    is_fb_second = ts_de.duplicated(keep="first")

    q4_df = pd.DataFrame(
        {
            "timestamp_utc": expected_15m,
            "timestamp_de": ts_de,
            "date": ts_de.strftime("%Y-%m-%d"),
            "hour": ts_de.hour.astype("int64"),
            "quarter": (ts_de.minute // 15).astype("int64"),
            "is_dst_fallback_second_hour": is_fb_second.astype(bool),
            "price_da_15m_eur_mwh": filled,
        }
    )[list(_Q4_COLUMNS)]

    q4_audit = {
        "rows": int(len(q4_df)),
        "raw_missing_quarters": raw_missing,
        "short_gap_quarters_flagged": int(short_m.sum()),
        "long_gap_quarters_flagged": int(long_m.sum()),
        "long_gap_events": q4_events,
    }
    return q4_df, q4_audit


def build_panel_and_q4_15m(
    raw_series: dict[str, pd.DataFrame],
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Transform raw UTC ENTSO-E frames into ``panel_de`` and ``prices_15m_q4_2025_de``."""
    tz = str(cfg["project"]["timezone"])
    start_local = pd.Timestamp(f"{cfg['data']['start_date']} 00:00:00", tz=tz)
    end_local = pd.Timestamp(f"{cfg['data']['end_date']} 00:00:00", tz=tz)
    cutover_local = pd.Timestamp(f"{cfg['data']['sdac_15m_cutover']} 00:00:00", tz=tz)
    short_gap_hours = int(cfg["data"]["short_gap_hours"])
    bounds = cfg["data"]["bounds"]

    start_utc = start_local.tz_convert("UTC")
    end_utc = end_local.tz_convert("UTC")
    cutover_utc = cutover_local.tz_convert("UTC")

    utc_hourly_grid = pd.date_range(start_utc, end_utc - pd.Timedelta(hours=1), freq="h", tz="UTC")
    full_local_grid = pd.date_range(
        start_local.tz_localize(None),
        end_local.tz_localize(None) - pd.Timedelta(hours=1),
        freq="h",
    )

    da_h, da_src, da_partial = _resample_to_utc_hourly(
        raw_series["da_prices"],
        ["price_da_eur_mwh"],
        utc_hourly_grid,
        subhourly_from_utc=cutover_utc,
    )
    load_h, load_src, load_partial = _resample_to_utc_hourly(
        raw_series["load_forecast"], ["load_forecast_mw"], utc_hourly_grid
    )
    ws_h, ws_src, ws_partial = _resample_to_utc_hourly(
        raw_series["wind_solar_forecast"],
        ["solar_mw", "wind_onshore_mw", "wind_offshore_mw"],
        utc_hourly_grid,
    )

    utc_df = pd.concat([da_h, load_h, ws_h], axis=1)
    any_smard = (
        (da_src == "smard_fallback")
        | (load_src == "smard_fallback")
        | (ws_src == "smard_fallback")
    )
    utc_df["data_source"] = np.where(any_smard, "smard_fallback", "entsoe")

    raw_missing_counts = {col: int(utc_df[col].isna().sum()) for col in _BASE_VALUE_COLS}

    short_any = np.zeros(len(utc_hourly_grid), dtype=bool)
    long_any = np.zeros(len(utc_hourly_grid), dtype=bool)
    short_events: list[dict[str, Any]] = []
    long_events: list[dict[str, Any]] = []
    for col in _BASE_VALUE_COLS:
        filled_vals, s_mask, l_mask, events = _fill_series_gaps(
            utc_df[col].to_numpy(dtype="float64"),
            utc_hourly_grid,
            tz=tz,
            column=col,
            short_gap_limit=short_gap_hours,
        )
        utc_df[col] = filled_vals
        short_any |= s_mask
        long_any |= l_mask
        short_events.extend(ev for ev in events if ev.get("kind") == "short")
        long_events.extend(ev for ev in events if ev.get("kind") == "long")

    utc_df["short_gap_interp"] = short_any
    utc_df["long_gap_flag"] = long_any

    # Map UTC hourly grid onto local Europe/Berlin naive wall-clock hours
    local_ts = utc_hourly_grid.tz_convert(tz).tz_localize(None)
    local_counts = pd.Series(local_ts).value_counts()
    dst_avg_ts = set(local_counts.loc[local_counts > 1].index)
    dst_interp_ts = set(full_local_grid.difference(pd.DatetimeIndex(local_ts)))

    utc_df["_local_ts"] = local_ts
    grouped_num = utc_df.groupby("_local_ts", sort=True)[list(_BASE_VALUE_COLS)].mean()
    grouped_short = utc_df.groupby("_local_ts", sort=True)["short_gap_interp"].any()
    grouped_long = utc_df.groupby("_local_ts", sort=True)["long_gap_flag"].any()
    grouped_src = (
        utc_df.assign(_fb=(utc_df["data_source"] == "smard_fallback").astype(int))
        .groupby("_local_ts", sort=True)["_fb"]
        .max()
        .map(lambda v: "smard_fallback" if int(v) == 1 else "entsoe")
    )

    panel = grouped_num.reindex(full_local_grid)
    # Linear midpoint interpolation for DST spring-forward non-existent 02:00 hour
    panel[list(_BASE_VALUE_COLS)] = panel[list(_BASE_VALUE_COLS)].interpolate(method="linear")
    panel["short_gap_interp"] = grouped_short.reindex(full_local_grid, fill_value=False).astype(bool)
    panel["long_gap_flag"] = grouped_long.reindex(full_local_grid, fill_value=False).astype(bool)
    panel["data_source"] = grouped_src.reindex(full_local_grid, fill_value="entsoe").astype(str)

    # Recompute exact physical identities AFTER DST aggregation/interpolation
    panel["wind_total_mw"] = panel["wind_onshore_mw"] + panel["wind_offshore_mw"]
    panel["ren_total_mw"] = panel["solar_mw"] + panel["wind_total_mw"]
    panel["residual_load_mw"] = panel["load_forecast_mw"] - panel["ren_total_mw"]
    panel["residual_load_ramp_mw"] = panel["residual_load_mw"].diff(1).fillna(0.0)

    ts_idx = panel.index
    dst_flags = np.full(len(ts_idx), "ok", dtype=object)
    for pos, ts_val in enumerate(ts_idx):
        if ts_val in dst_interp_ts:
            dst_flags[pos] = "dst_interp"
        elif ts_val in dst_avg_ts:
            dst_flags[pos] = "dst_avg"

    short_arr = panel["short_gap_interp"].to_numpy(dtype=bool)
    long_arr = panel["long_gap_flag"].to_numpy(dtype=bool)
    gap_flags = np.where(
        long_arr,
        "long_gap_flag",
        np.where(
            short_arr,
            "short_gap_interp",
            np.where(dst_flags != "ok", dst_flags, "ok"),
        ),
    )

    cutover_naive = cutover_local.tz_localize(None)
    panel_out = panel.reset_index().rename(columns={"index": "timestamp_de"})
    panel_out["date"] = panel_out["timestamp_de"].dt.strftime("%Y-%m-%d")
    panel_out["year"] = panel_out["timestamp_de"].dt.year.astype("int64")
    panel_out["month"] = panel_out["timestamp_de"].dt.month.astype("int64")
    panel_out["day_of_week"] = panel_out["timestamp_de"].dt.day_of_week.astype("int64")
    panel_out["hour"] = panel_out["timestamp_de"].dt.hour.astype("int64")
    panel_out["dst_flag"] = dst_flags.astype(str)
    panel_out["da_resolution"] = np.where(
        panel_out["timestamp_de"] >= cutover_naive, "15min_agg", "60min"
    )
    panel_out["gap_flag"] = gap_flags.astype(str)
    panel_out = panel_out[list(_PANEL_COLUMNS)]

    q4_df, q4_audit = _build_q4_15m(
        raw_series["da_prices"],
        cutover_utc=cutover_utc,
        end_utc=end_utc,
        tz=tz,
        short_gap_hours=short_gap_hours,
    )

    validate_physical_bounds(panel_out, bounds, q4_df)

    audit = {
        "panel_rows": int(len(panel_out)),
        "q4_15m_rows": int(len(q4_df)),
        "dst_counts": {
            "dst_interp": int((panel_out["dst_flag"] == "dst_interp").sum()),
            "dst_avg": int((panel_out["dst_flag"] == "dst_avg").sum()),
        },
        "gap_summary": {
            "raw_missing_utc_hours_by_col": raw_missing_counts,
            "partial_quarter_hours_by_series": {
                "da_prices_post_cutover": da_partial,
                "load_forecast": load_partial,
                "wind_solar_forecast": ws_partial,
            },
            "short_gap_hours_flagged": int(panel_out["short_gap_interp"].sum()),
            "long_gap_hours_flagged": int(panel_out["long_gap_flag"].sum()),
            "short_gap_events": short_events,
            "long_gap_events": long_events,
        },
        "q4_15m_audit": q4_audit,
        "source_counts": {
            k: int(v) for k, v in panel_out["data_source"].value_counts().to_dict().items()
        },
    }
    return panel_out, q4_df, audit


def audit_negative_prices_eeg51(
    prices: pd.Series,
    timestamps_de: pd.Series | pd.DatetimeIndex,
    min_consecutive_hours: int = 4,
) -> dict[str, Any]:
    """Compute negative-price hours, consecutive streaks, blocks, and calendar days (EEG §51)."""
    p = np.asarray(prices, dtype="float64")
    ts = pd.DatetimeIndex(timestamps_de)
    if len(p) != len(ts):
        raise ValueError(f"Length mismatch: prices={len(p)}, timestamps={len(ts)}")

    neg_mask = p < 0.0
    runs = _find_nan_runs(neg_mask)
    lengths = [end - start + 1 for start, end in runs]

    def _threshold_stats(k: int) -> tuple[int, int, int]:
        qualifying = [(s, e) for (s, e) in runs if (e - s + 1) >= k]
        blocks = len(qualifying)
        hours = sum(e - s + 1 for s, e in qualifying)
        days: set[str] = set()
        for s, e in qualifying:
            for d in ts[s : e + 1].strftime("%Y-%m-%d").unique():
                days.add(str(d))
        return blocks, hours, len(days)

    b4, h4, d4 = _threshold_stats(min_consecutive_hours)
    b3, h3, d3 = _threshold_stats(3)
    b2, h2, d2 = _threshold_stats(2)
    b1, h1, d1 = _threshold_stats(1)

    return {
        "total_hours": int(len(p)),
        "negative_hours": int(neg_mask.sum()),
        "negative_share_pct": round(100.0 * float(neg_mask.sum()) / len(p), 2) if len(p) else 0.0,
        "non_positive_hours": int((p <= 0.0).sum()),
        "max_negative_streak_hours": int(max(lengths)) if lengths else 0,
        "blocks_ge_4h": b4,
        "hours_in_blocks_ge_4h": h4,
        "days_with_block_ge_4h": d4,
        "blocks_ge_3h": b3,
        "hours_in_blocks_ge_3h": h3,
        "days_with_block_ge_3h": d3,
        "blocks_ge_2h": b2,
        "hours_in_blocks_ge_2h": h2,
        "days_with_block_ge_2h": d2,
        "blocks_ge_1h": b1,
        "hours_in_blocks_ge_1h": h1,
        "days_with_block_ge_1h": d1,
    }


def compute_year_summary(panel: pd.DataFrame, q4_15m: pd.DataFrame) -> dict[str, Any]:
    """Summarize 2023/2024/2025 price distributions, EEG §51 metrics, and Q4 15m vs 60m spreads."""
    by_year: dict[str, dict[str, Any]] = {}
    for year in sorted(panel["year"].unique()):
        sub = panel.loc[panel["year"] == year]
        p = sub["price_da_eur_mwh"]
        daily_spread = sub.groupby("date")["price_da_eur_mwh"].agg(lambda s: float(s.max() - s.min()))
        eeg = audit_negative_prices_eeg51(p, sub["timestamp_de"], min_consecutive_hours=4)
        by_year[str(int(year))] = {
            "hours": int(len(sub)),
            "days": int(sub["date"].nunique()),
            "mean_eur_mwh": round(float(p.mean()), 2),
            "median_eur_mwh": round(float(p.median()), 2),
            "std_eur_mwh": round(float(p.std(ddof=1)), 2),
            "min_eur_mwh": round(float(p.min()), 2),
            "p05_eur_mwh": round(float(p.quantile(0.05)), 2),
            "p95_eur_mwh": round(float(p.quantile(0.95)), 2),
            "max_eur_mwh": round(float(p.max()), 2),
            "mean_daily_spread_eur_mwh": round(float(daily_spread.mean()), 2),
            "median_daily_spread_eur_mwh": round(float(daily_spread.median()), 2),
            "mean_load_mw": round(float(sub["load_forecast_mw"].mean()), 1),
            "mean_solar_mw": round(float(sub["solar_mw"].mean()), 1),
            "mean_wind_onshore_mw": round(float(sub["wind_onshore_mw"].mean()), 1),
            "mean_wind_offshore_mw": round(float(sub["wind_offshore_mw"].mean()), 1),
            "mean_residual_load_mw": round(float(sub["residual_load_mw"].mean()), 1),
            "eeg51": eeg,
        }

    # Q4 2025 15-min vs 60-min aggregated daily spread comparison
    q4_60m = panel.loc[panel["timestamp_de"] >= pd.Timestamp("2025-10-01 00:00:00")]
    spread_60m = q4_60m.groupby("date")["price_da_eur_mwh"].agg(lambda s: float(s.max() - s.min()))
    spread_15m = q4_15m.groupby("date")["price_da_15m_eur_mwh"].agg(lambda s: float(s.max() - s.min()))
    common_dates = spread_60m.index.intersection(spread_15m.index)
    mean_60m = float(spread_60m.loc[common_dates].mean())
    mean_15m = float(spread_15m.loc[common_dates].mean())
    uplift_eur = mean_15m - mean_60m
    uplift_pct = 100.0 * uplift_eur / mean_60m if mean_60m > 0 else float("nan")

    # Within-hour dispersion across Q4 2025 (UTC hours)
    q4_utc_h = q4_15m.assign(_uh=q4_15m["timestamp_utc"].dt.floor("h"))
    within_h_range = q4_utc_h.groupby("_uh")["price_da_15m_eur_mwh"].agg(lambda s: float(s.max() - s.min()))

    q4_comparison = {
        "n_days": int(len(common_dates)),
        "q4_hours_60m": int(len(q4_60m)),
        "q4_quarters_15m": int(len(q4_15m)),
        "mean_daily_spread_60m_eur_mwh": round(mean_60m, 2),
        "mean_daily_spread_15m_eur_mwh": round(mean_15m, 2),
        "spread_uplift_eur_mwh": round(uplift_eur, 2),
        "spread_uplift_pct": round(uplift_pct, 2),
        "median_daily_spread_60m_eur_mwh": round(float(spread_60m.loc[common_dates].median()), 2),
        "median_daily_spread_15m_eur_mwh": round(float(spread_15m.loc[common_dates].median()), 2),
        "max_15m_price_eur_mwh": round(float(q4_15m["price_da_15m_eur_mwh"].max()), 2),
        "min_15m_price_eur_mwh": round(float(q4_15m["price_da_15m_eur_mwh"].min()), 2),
        "neg_quarters_15m": int((q4_15m["price_da_15m_eur_mwh"] < 0.0).sum()),
        "mean_within_hour_range_eur_mwh": round(float(within_h_range.mean()), 2),
        "p95_within_hour_range_eur_mwh": round(float(within_h_range.quantile(0.95)), 2),
        "max_within_hour_range_eur_mwh": round(float(within_h_range.max()), 2),
        "hours_with_range_gt_20_eur": int((within_h_range > 20.0).sum()),
    }

    full_eeg = audit_negative_prices_eeg51(
        panel["price_da_eur_mwh"], panel["timestamp_de"], min_consecutive_hours=4
    )
    return {"by_year": by_year, "eeg51_full_2023_2025": full_eeg, "q4_2025_comparison": q4_comparison}


def render_phase1_report(
    audit: dict[str, Any],
    summary: dict[str, Any],
    telemetry: dict[str, Any],
    panel_bytes: int,
    q4_bytes: int,
    elapsed_s: float,
) -> str:
    """Render concise, auditable Markdown for ``reports/phase_1.md``."""
    lines = [
        "# Phase 1 Report — 2023–2025 `DE_LU` Ingestion, Cleaning & EEG §51 Audit",
        "",
        f"> **Status**: PASS (`panel_de.parquet`: `{audit['panel_rows']:,}` rows, `{panel_bytes:,}` bytes; "
        f"`prices_15m_q4_2025_de.parquet`: `{audit['q4_15m_rows']:,}` rows, `{q4_bytes:,}` bytes; zero NaNs).",
        "",
        "## 1. Ingestion & Checkpoint Telemetry",
        "",
        f"- **Run elapsed**: `{elapsed_s:.2f}s`",
        f"- **API calls**: `{telemetry['api_calls']}` | **Cache hits**: `{telemetry['cache_hits']}` "
        f"(monthly checkpoints in gitignored `data/raw/{{series}}_{{YYYY-MM}}.parquet`, `±2h` UTC margin)",
        f"- **Provenance counts (`panel_de`)**: `{audit['source_counts']}`",
        f"- **SMARD.de fallbacks triggered**: `{len(telemetry['fallback_months'])}`",
        "",
        "## 2. 2023–2025 `DE_LU` Day-Ahead Price & Fundamental Summary",
        "",
        "| Year | Days | Hours | Mean | Median | Std | Min | P05 | P95 | Max | Mean Daily Spread | Mean Load (MW) | Mean Solar (MW) | Mean Wind On (MW) | Mean Wind Off (MW) | Mean Residual (MW) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for year, stats in summary["by_year"].items():
        lines.append(
            f"| {year} | {stats['days']} | {stats['hours']:,} | {stats['mean_eur_mwh']:.2f} | "
            f"{stats['median_eur_mwh']:.2f} | {stats['std_eur_mwh']:.2f} | {stats['min_eur_mwh']:.2f} | "
            f"{stats['p05_eur_mwh']:.2f} | {stats['p95_eur_mwh']:.2f} | {stats['max_eur_mwh']:.2f} | "
            f"{stats['mean_daily_spread_eur_mwh']:.2f} | {stats['mean_load_mw']:,.1f} | "
            f"{stats['mean_solar_mw']:,.1f} | {stats['mean_wind_onshore_mw']:,.1f} | "
            f"{stats['mean_wind_offshore_mw']:,.1f} | {stats['mean_residual_load_mw']:,.1f} |"
        )

    lines.extend(
        [
            "",
            "*All prices in `EUR/MWh`; pre-`2025-10-01` native `60min`, post-`2025-10-01` hourly mean of native `15min` SDAC MTU.*",
            "",
            "## 3. Negative-Price Hours & EEG §51 Consecutive-Block Audit",
            "",
            "| Period | Neg Hours (`<0`) | Share (%) | `<=0` Hours | Max Streak (h) | `>=4h` Blocks | `>=4h` Days | `>=3h` Blocks | `>=3h` Days | `>=2h` Blocks | `>=1h` Blocks |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for year, stats in summary["by_year"].items():
        e = stats["eeg51"]
        lines.append(
            f"| {year} | {e['negative_hours']} | {e['negative_share_pct']:.2f}% | {e['non_positive_hours']} | "
            f"{e['max_negative_streak_hours']} | {e['blocks_ge_4h']} | {e['days_with_block_ge_4h']} | "
            f"{e['blocks_ge_3h']} | {e['days_with_block_ge_3h']} | {e['blocks_ge_2h']} | {e['blocks_ge_1h']} |"
        )
    fe = summary["eeg51_full_2023_2025"]
    lines.append(
        f"| **2023–2025** | **{fe['negative_hours']}** | **{fe['negative_share_pct']:.2f}%** | **{fe['non_positive_hours']}** | "
        f"**{fe['max_negative_streak_hours']}** | **{fe['blocks_ge_4h']}** | **{fe['days_with_block_ge_4h']}** | "
        f"**{fe['blocks_ge_3h']}** | **{fe['days_with_block_ge_3h']}** | **{fe['blocks_ge_2h']}** | **{fe['blocks_ge_1h']}** |"
    )

    lines.extend(
        [
            "",
            "> **Note on statutory context**: German EEG §51 rules depend on plant commissioning cohort: "
            "older cohorts (EEG 2021/2017) use multi-hour thresholds (`>=4h`/`>=6h`), 2023–Feb 24, 2025 "
            "cohorts follow EEG 2023's stepped hourly thresholds, and newly commissioned systems from "
            "February 25, 2025 onward (*Solarspitzengesetz*) lose market-premium eligibility from the "
            "first negative quarter-hour (with §51a extension). The table reports `>=4h`, `>=3h`, `>=2h`, "
            "and `>=1h` uniformly on the hourly panel; blocks spanning midnight count once in `Blocks` "
            "and contribute each overlapped calendar date to `Days`.",
            "",
            "## 4. Q4 2025 Native 15-Minute vs 60-Minute Spread Comparison (`2025-10-01`..`2025-12-31`)",
            "",
        ]
    )
    q = summary["q4_2025_comparison"]
    lines.extend(
        [
            f"- **Coverage**: `{q['n_days']}` local days (`{q['q4_hours_60m']:,}` hourly rows vs `{q['q4_quarters_15m']:,}` 15-min rows, incl. `2025-10-26` DST fall-back extra 4 quarters)",
            f"- **Mean daily min–max spread (`60min` agg)**: `{q['mean_daily_spread_60m_eur_mwh']:.2f} EUR/MWh` (median `{q['median_daily_spread_60m_eur_mwh']:.2f}`)",
            f"- **Mean daily min–max spread (`15min` raw)**: `{q['mean_daily_spread_15m_eur_mwh']:.2f} EUR/MWh` (median `{q['median_daily_spread_15m_eur_mwh']:.2f}`)",
            f"- **Daily spread uplift (`15min` vs `60min`)**: **`+{q['spread_uplift_eur_mwh']:.2f} EUR/MWh` (`+{q['spread_uplift_pct']:.2f}%`)**",
            f"- **15-min extremes**: min `{q['min_15m_price_eur_mwh']:.2f}`, max `{q['max_15m_price_eur_mwh']:.2f} EUR/MWh`; negative quarters: `{q['neg_quarters_15m']}`",
            f"- **Within-hour range (15-min max − min)**: mean `{q['mean_within_hour_range_eur_mwh']:.2f}`, P95 `{q['p95_within_hour_range_eur_mwh']:.2f}`, max `{q['max_within_hour_range_eur_mwh']:.2f} EUR/MWh` (`{q['hours_with_range_gt_20_eur']}` hours `> 20 EUR/MWh`)",
            "",
            "*Spread comparison measures raw price min–max envelope only; exact BESS arbitrage revenue uplift (H4a) is solved via MILP in Task 4.*",
            "",
            "## 5. Missingness, DST & Data Quality Audit",
            "",
            f"- **DST events handled**: `dst_interp = {audit['dst_counts']['dst_interp']}` (23h spring-forward `02:00` midpoint), "
            f"`dst_avg = {audit['dst_counts']['dst_avg']}` (25h fall-back `02:00` average of both UTC hours / 8 quarters)",
            f"- **Raw missing UTC hours (pre-fill)**: `{audit['gap_summary']['raw_missing_utc_hours_by_col']}`",
            f"- **Partial quarter-hours (`1..3` of `4` obs/UTC hour)**: `{audit['gap_summary']['partial_quarter_hours_by_series']}`",
            f"- **Short gaps interpolated (`<=3h`)**: `{audit['gap_summary']['short_gap_hours_flagged']}` hours flagged `short_gap_interp`",
            f"- **Long/boundary gaps (`>3h`)**: `{audit['gap_summary']['long_gap_hours_flagged']}` hours flagged `long_gap_flag`",
            f"- **Q4 2025 15-min missing quarters (pre-fill)**: `{audit['q4_15m_audit']['raw_missing_quarters']}` "
            f"(short=`{audit['q4_15m_audit']['short_gap_quarters_flagged']}`, long=`{audit['q4_15m_audit']['long_gap_quarters_flagged']}`)",
        ]
    )
    short_events = audit["gap_summary"].get("short_gap_events", [])
    if short_events:
        lines.extend(
            [
                "",
                "### Short Gap Events (`<=3h`, Linearly Interpolated)",
                "",
                "| Column | Start (`Europe/Berlin`) | End (`Europe/Berlin`) | Steps | Fill |",
                "|---|---|---|---:|---|",
            ]
        )
        for ev in short_events:
            lines.append(
                f"| `{ev['column']}` | `{ev['start_de']}` | `{ev['end_de']}` | {ev['steps']} | `{ev['fill_method']}` |"
            )

    long_events = [
        ev for ev in (audit["gap_summary"]["long_gap_events"] + audit["q4_15m_audit"]["long_gap_events"])
        if ev.get("kind", "long") == "long"
    ]
    if long_events:
        lines.extend(
            [
                "",
                "### Long / Boundary Gap Events",
                "",
                "| Column | Start (`Europe/Berlin`) | End (`Europe/Berlin`) | Steps | Interior | Causal Fill |",
                "|---|---|---|---:|---|---|",
            ]
        )
        for ev in long_events:
            lines.append(
                f"| `{ev['column']}` | `{ev['start_de']}` | `{ev['end_de']}` | {ev['steps']} | {ev['is_interior']} | `{ev['fill_method']}` |"
            )

    lines.append("")
    return "\n".join(lines)


def run_pipeline(
    cfg: dict[str, Any] | None = None,
    write_report: bool = True,
) -> dict[str, Any]:
    """Run checkpointed 2023-2025 ingestion, cleaning, Parquet writes, and Phase 1 report."""
    t0 = time.monotonic()
    active_cfg = load_config() if cfg is None else cfg
    processed_dir = resolve_within_repo(active_cfg["data"]["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    ingestor = ENTSOEIngestor(active_cfg)
    raw_series = ingestor.fetch_all_months()
    panel, q4_15m, audit = build_panel_and_q4_15m(raw_series, active_cfg)

    panel_path = write_parquet_atomic(
        panel,
        processed_dir / "panel_de.parquet",
        base_dir=processed_dir,
        compression="zstd",
        index=False,
    )
    q4_path = write_parquet_atomic(
        q4_15m,
        processed_dir / "prices_15m_q4_2025_de.parquet",
        base_dir=processed_dir,
        compression="zstd",
        index=False,
    )

    elapsed_s = time.monotonic() - t0
    summary = compute_year_summary(panel, q4_15m)
    telemetry = ingestor.telemetry()
    panel_bytes = panel_path.stat().st_size
    q4_bytes = q4_path.stat().st_size

    if write_report:
        report_path = resolve_within_repo("reports/phase_1.md")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            render_phase1_report(audit, summary, telemetry, panel_bytes, q4_bytes, elapsed_s),
            encoding="utf-8",
        )

    return {
        "panel_rows": int(len(panel)),
        "panel_bytes": int(panel_bytes),
        "q4_15m_rows": int(len(q4_15m)),
        "q4_15m_bytes": int(q4_bytes),
        "elapsed_s": round(elapsed_s, 2),
        "telemetry": telemetry,
        "audit": audit,
        "summary": summary,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: ``python -m de_bess.data.cleaning``."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Ingest and clean 2023-2025 DE_LU ENTSO-E data.")
    parser.add_argument("--no-report", action="store_true", help="Skip overwriting reports/phase_1.md")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    result = run_pipeline(write_report=not args.no_report)
    print(json.dumps(
        {
            "panel_rows": result["panel_rows"],
            "panel_bytes": result["panel_bytes"],
            "q4_15m_rows": result["q4_15m_rows"],
            "q4_15m_bytes": result["q4_15m_bytes"],
            "elapsed_s": result["elapsed_s"],
            "telemetry": result["telemetry"],
            "dst_counts": result["audit"]["dst_counts"],
            "gap_summary": result["audit"]["gap_summary"],
            "q4_15m_audit": result["audit"]["q4_15m_audit"],
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
