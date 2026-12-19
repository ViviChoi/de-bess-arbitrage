"""End-to-end 2025 DE-LU BESS arbitrage, CVaR80 stochastic MILP & Q4 15m pipeline CLI.

Usage:
    python -m de_bess.pipeline
    python -m de_bess.pipeline --recompute-forecasts
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from de_bess.config import (
    REPO_ROOT,
    load_benchmarks,
    load_config,
    resolve_within_repo,
    verify_oos_lock,
)
from de_bess.data.cleaning import audit_negative_prices_eeg51
from de_bess.models.arena import run_forecasting_arena
from de_bess.models.ensemble import (
    MODEL_NAMES,
    build_scenario_pool,
    compute_forecast_metrics,
    mean_pinball_loss,
)
from de_bess.optimization.milp import (
    DeterministicBESSSolver,
    StochasticCVaRSolver,
    evaluate_dispatch_on_prices,
    run_rolling_strategy,
)

ALL_STRATEGIES: tuple[str, ...] = (
    "perfect_foresight",
    "rule_quantile",
    "naive",
    "lear_vanilla",
    "lear_short",
    "lear_long",
    "lgbm",
    "ens_equal",
    "ens_ewa",
    "stochastic_ewa",
)

KEY_HOURLY_STRATEGIES: tuple[str, ...] = (
    "perfect_foresight",
    "ens_ewa",
    "stochastic_ewa",
    "lear_long",
    "rule_quantile",
)

_SEASON_MAP = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}
_MONTH_LABELS = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}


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


def _atomic_write_json(payload: dict[str, Any], path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink target: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".part") as tmp:
            tmp_path = Path(tmp.name)
        text = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
        tmp_path.write_text(text, encoding="utf-8")
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


def _build_causal_lookbacks(
    panel: pd.DataFrame,
    target_dates: list[str],
    v_end_days: int = 7,
    rule_days: int = 7,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Build strictly causal ``<= D-1`` terminal price means and 7-day quantile pools."""
    day_prices = (
        panel.sort_values("timestamp_de")
        .groupby("date")["price_da_eur_mwh"]
        .apply(lambda s: s.to_numpy(dtype=np.float64))
        .to_dict()
    )
    all_dates = sorted(day_prices.keys())
    date_pos = {d: i for i, d in enumerate(all_dates)}

    v_ends = np.zeros(len(target_dates), dtype=np.float64)
    prior_map: dict[str, np.ndarray] = {}
    for idx, d_str in enumerate(target_dates):
        pos = date_pos[d_str]
        if pos < max(v_end_days, rule_days):
            raise ValueError(f"Insufficient prior history before {d_str} (pos={pos}).")
        v_slice = np.concatenate([day_prices[all_dates[j]] for j in range(pos - v_end_days, pos)])
        r_slice = np.concatenate([day_prices[all_dates[j]] for j in range(pos - rule_days, pos)])
        v_ends[idx] = float(np.mean(v_slice))
        prior_map[d_str] = r_slice
    return v_ends, prior_map


def _build_daily_fundamentals(panel_2025: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 2025 hourly physical fundamentals and classify 3 mutually exclusive weather regimes."""
    daily = (
        panel_2025.sort_values("timestamp_de")
        .groupby("date", as_index=False)
        .agg(
            month=("month", "first"),
            day_of_week=("day_of_week", "first"),
            price_min_eur_mwh=("price_da_eur_mwh", "min"),
            price_max_eur_mwh=("price_da_eur_mwh", "max"),
            price_mean_eur_mwh=("price_da_eur_mwh", "mean"),
            neg_price_hours=("price_da_eur_mwh", lambda s: int((s < 0.0).sum())),
            solar_mw_mean=("solar_mw", "mean"),
            solar_mw_peak=("solar_mw", "max"),
            wind_onshore_mw_mean=("wind_onshore_mw", "mean"),
            wind_offshore_mw_mean=("wind_offshore_mw", "mean"),
            wind_total_mw_mean=("wind_total_mw", "mean"),
            load_forecast_mw_mean=("load_forecast_mw", "mean"),
            residual_load_mw_mean=("residual_load_mw", "mean"),
        )
    )
    daily["price_spread_eur_mwh"] = daily["price_max_eur_mwh"] - daily["price_min_eur_mwh"]
    daily["season"] = daily["month"].map(_SEASON_MAP)
    daily["is_weekend"] = daily["day_of_week"].isin([5, 6])

    solar_med = float(daily["solar_mw_mean"].median())
    res_p75 = float(daily["residual_load_mw_mean"].quantile(0.75))
    wind_p40 = float(daily["wind_total_mw_mean"].quantile(0.40))

    pv_neg_mask = (daily["neg_price_hours"] >= 1) & (daily["solar_mw_mean"] >= solar_med)
    # Textbook German Dunkelflaute proxy: low wind (<=P40) + high residual load (>=P75)
    dunk_mask = (~pv_neg_mask) & (daily["residual_load_mw_mean"] >= res_p75) & (daily["wind_total_mw_mean"] <= wind_p40)
    daily["weather_regime"] = np.where(
        pv_neg_mask,
        "PV Deep Negative",
        np.where(dunk_mask, "Winter Dunkelflaute Spike", "Normal Low-Vol"),
    )
    return daily


def _compute_2024_vs_2025(
    panel: pd.DataFrame,
    regimes: dict[str, dict[str, Any]],
    power_mw: float,
    energy_mwh: float,
    max_daily_cycles: float,
    v_end_days: int,
    det_solver: DeterministicBESSSolver,
) -> pd.DataFrame:
    """Compute monthly & annual 2024 vs 2025 PF revenue, negative hours & EEG §51 blocks."""
    rows: list[dict[str, Any]] = []
    for year in (2024, 2025):
        sub = panel.loc[panel["year"] == year].sort_values("timestamp_de").reset_index(drop=True)
        dates = sorted(sub["date"].unique().tolist())
        # Strict 24h rows per local day in panel_de.parquet
        mat = sub["price_da_eur_mwh"].to_numpy(dtype=np.float64).reshape(len(dates), 24)
        v_ends, _ = _build_causal_lookbacks(panel, dates, v_end_days=v_end_days, rule_days=v_end_days)

        pf_daily: dict[str, pd.DataFrame] = {}
        for reg_name in ("realistic", "ideal"):
            rcfg = regimes[reg_name]
            out = run_rolling_strategy(
                dates=dates,
                realized_prices=mat,
                forecast_prices=mat,
                v_end_values=v_ends,
                rte=float(rcfg["round_trip_efficiency"]),
                c_deg_eur_mwh=float(rcfg["c_deg_eur_mwh"]),
                max_daily_cycles=max_daily_cycles,
                tie_breaker_eur_mwh=float(rcfg["tie_breaker_eur_mwh"]),
                power_mw=power_mw,
                energy_mwh=energy_mwh,
                soc_init=0.5,
                daily_reset=False,
                det_solver=det_solver,
                pf_solver=det_solver,
            )["daily"]
            out["month"] = pd.to_datetime(out["date"]).dt.month
            pf_daily[reg_name] = out

        for month in list(range(1, 13)) + [0]:
            if month == 0:
                p_slice = sub
                d_real = pf_daily["realistic"]
                d_ideal = pf_daily["ideal"]
                period_label = "Annual"
            else:
                p_slice = sub.loc[sub["month"] == month].reset_index(drop=True)
                d_real = pf_daily["realistic"].loc[pf_daily["realistic"]["month"] == month]
                d_ideal = pf_daily["ideal"].loc[pf_daily["ideal"]["month"] == month]
                period_label = f"{year}-{month:02d}"

            prices = p_slice["price_da_eur_mwh"].to_numpy(dtype=np.float64)
            eeg = audit_negative_prices_eeg51(prices, p_slice["timestamp_de"], min_consecutive_hours=4)
            daily_spread = p_slice.groupby("date")["price_da_eur_mwh"].agg(lambda s: float(s.max() - s.min()))
            rows.append(
                {
                    "year": int(year),
                    "month": int(month),
                    "period": period_label,
                    "days": int(p_slice["date"].nunique()),
                    "hours": int(len(p_slice)),
                    "mean_price_eur_mwh": float(np.mean(prices)),
                    "std_price_eur_mwh": float(np.std(prices, ddof=1)) if len(prices) > 1 else 0.0,
                    "min_price_eur_mwh": float(np.min(prices)),
                    "max_price_eur_mwh": float(np.max(prices)),
                    "mean_daily_spread_eur_mwh": float(daily_spread.mean()),
                    "neg_hours": int(eeg["negative_hours"]),
                    "neg_share_pct": float(eeg["negative_share_pct"]),
                    "zero_or_neg_hours": int(eeg["non_positive_hours"]),
                    "eeg_blocks_ge4h": int(eeg["blocks_ge_4h"]),
                    "eeg_days_ge4h": int(eeg["days_with_block_ge_4h"]),
                    "eeg_blocks_ge1h": int(eeg["blocks_ge_1h"]),
                    "pf_realistic_net_eur_mw": float(d_real["net_profit_eur"].sum()),
                    "pf_ideal_net_eur_mw": float(d_ideal["net_profit_eur"].sum()),
                    "pf_realistic_efc": float(d_real["efc"].sum()),
                    "pf_ideal_efc": float(d_ideal["efc"].sum()),
                }
            )
    return pd.DataFrame(rows)


def _compute_q4_15m_uplift(
    panel: pd.DataFrame,
    prices_15m: pd.DataFrame,
    regimes: dict[str, dict[str, Any]],
    power_mw: float,
    energy_mwh: float,
    max_daily_cycles: float,
    v_end_days: int,
    det_solver_24: DeterministicBESSSolver,
) -> pd.DataFrame:
    """Compare Q4 2025 native 15m vs hourly 60m across PF upper bound and D-1 persistence."""
    q4 = prices_15m.sort_values("timestamp_utc").reset_index(drop=True)
    q4_dates = sorted(q4["date"].unique().tolist())
    v_ends, _ = _build_causal_lookbacks(panel, q4_dates, v_end_days=v_end_days, rule_days=v_end_days)

    panel_day_map = (
        panel.sort_values("timestamp_de")
        .groupby("date")["price_da_eur_mwh"]
        .apply(lambda s: s.to_numpy(dtype=np.float64))
        .to_dict()
    )
    q4_15m_real: dict[str, np.ndarray] = {}
    q4_15m_non_dup: dict[str, np.ndarray] = {}
    for d_str, grp in q4.groupby("date", sort=True):
        grp_s = grp.sort_values("timestamp_utc")
        q4_15m_real[d_str] = grp_s["price_da_15m_eur_mwh"].to_numpy(dtype=np.float64)
        q4_15m_non_dup[d_str] = grp_s.loc[~grp_s["is_dst_fallback_second_hour"], "price_da_15m_eur_mwh"].to_numpy(
            dtype=np.float64
        )

    # Strictly causal D-1 same-quarter persistence forecast mapping
    q4_15m_pers: dict[str, np.ndarray] = {}
    q4_60m_real: dict[str, np.ndarray] = {}
    q4_60m_pers: dict[str, np.ndarray] = {}
    for idx, d_str in enumerate(q4_dates):
        p_15 = q4_15m_real[d_str]
        p_60 = panel_day_map[d_str]
        q4_60m_real[d_str] = p_60

        prev_ts = (pd.Timestamp(d_str) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        q4_60m_pers[d_str] = panel_day_map[prev_ts]

        if idx == 0:
            # 2025-10-01: repeat 2025-09-30 hourly prices x4 (strictly causal)
            fc_15 = np.repeat(panel_day_map[prev_ts], 4)
        else:
            prev_96 = q4_15m_non_dup[prev_ts]
            assert len(prev_96) == 96, f"Expected 96 non-duplicate quarters on {prev_ts}, got {len(prev_96)}"
            if len(p_15) == 100:
                # 2025-10-26 DST fall-back day: duplicate D-1 hour-02 quarters (indices 8..12)
                fc_15 = np.concatenate([prev_96[:12], prev_96[8:12], prev_96[12:]])
            else:
                fc_15 = prev_96
        if len(fc_15) != len(p_15):
            raise ValueError(f"15m persistence length mismatch on {d_str}: {len(fc_15)} vs {len(p_15)}")
        q4_15m_pers[d_str] = fc_15

    solver_96 = DeterministicBESSSolver(power_mw=power_mw, energy_mwh=energy_mwh, n_steps=96, dt_hours=0.25)
    solver_100 = DeterministicBESSSolver(power_mw=power_mw, energy_mwh=energy_mwh, n_steps=100, dt_hours=0.25)

    daily_rows: list[dict[str, Any]] = []
    for strategy in ("perfect_foresight", "d1_persistence"):
        for reg_name in ("realistic", "ideal"):
            rcfg = regimes[reg_name]
            rte = float(rcfg["round_trip_efficiency"])
            c_deg = float(rcfg["c_deg_eur_mwh"])
            tb = float(rcfg["tie_breaker_eur_mwh"])
            soc_15 = 0.5
            soc_60 = 0.5
            for idx, d_str in enumerate(q4_dates):
                v_end = float(v_ends[idx])
                p15 = q4_15m_real[d_str]
                f15 = p15 if strategy == "perfect_foresight" else q4_15m_pers[d_str]
                s15 = solver_100 if len(p15) == 100 else solver_96
                r15 = s15.solve(
                    forecast_prices=f15,
                    soc_init=soc_15,
                    v_end=v_end,
                    rte=rte,
                    c_deg_eur_mwh=c_deg,
                    max_daily_cycles=max_daily_cycles,
                    tie_breaker_eur_mwh=tb,
                    daily_reset=False,
                )
                st15 = evaluate_dispatch_on_prices(r15.p_ch_mw, r15.p_dis_mw, p15, dt_hours=0.25, c_deg_eur_mwh=c_deg, energy_mwh=energy_mwh)
                soc_15 = float(r15.soc_profile[-1])

                p60 = q4_60m_real[d_str]
                f60 = p60 if strategy == "perfect_foresight" else q4_60m_pers[d_str]
                r60 = det_solver_24.solve(
                    forecast_prices=f60,
                    soc_init=soc_60,
                    v_end=v_end,
                    rte=rte,
                    c_deg_eur_mwh=c_deg,
                    max_daily_cycles=max_daily_cycles,
                    tie_breaker_eur_mwh=tb,
                    daily_reset=False,
                )
                st60 = evaluate_dispatch_on_prices(r60.p_ch_mw, r60.p_dis_mw, p60, dt_hours=1.0, c_deg_eur_mwh=c_deg, energy_mwh=energy_mwh)
                soc_60 = float(r60.soc_profile[-1])

                uplift_eur = st15["net_profit_eur"] - st60["net_profit_eur"]
                r60_nonpos = bool(st60["net_profit_eur"] <= 1e-6)
                uplift_pct = 0.0 if r60_nonpos else 100.0 * uplift_eur / st60["net_profit_eur"]
                daily_rows.append(
                    {
                        "period": d_str,
                        "month": d_str[:7],
                        "granularity": "daily",
                        "strategy": strategy,
                        "regime": reg_name,
                        "rev_15m_eur_mw": st15["net_profit_eur"],
                        "rev_60m_eur_mw": st60["net_profit_eur"],
                        "uplift_eur_mw": uplift_eur,
                        "uplift_pct": uplift_pct,
                        "rev_60m_nonpositive": r60_nonpos,
                        "gross_15m_eur_mw": st15["gross_da_eur"],
                        "gross_60m_eur_mw": st60["gross_da_eur"],
                        "wear_15m_eur_mw": st15["wear_cost_eur"],
                        "wear_60m_eur_mw": st60["wear_cost_eur"],
                        "efc_15m": st15["efc"],
                        "efc_60m": st60["efc"],
                        "days": 1,
                        "steps_15m": int(len(p15)),
                        "steps_60m": int(len(p60)),
                    }
                )

    ddf = pd.DataFrame(daily_rows)

    def _agg_block(frame: pd.DataFrame, period: str, gran: str, strategy: str, reg_name: str) -> dict[str, Any]:
        r15 = float(frame["rev_15m_eur_mw"].sum())
        r60 = float(frame["rev_60m_eur_mw"].sum())
        up = r15 - r60
        r60_nonpos = bool(r60 <= 1e-6)
        pct = 0.0 if r60_nonpos else 100.0 * up / r60
        return {
            "period": period,
            "month": period if gran == "monthly" else "Q4_2025",
            "granularity": gran,
            "strategy": strategy,
            "regime": reg_name,
            "rev_15m_eur_mw": r15,
            "rev_60m_eur_mw": r60,
            "uplift_eur_mw": up,
            "uplift_pct": pct,
            "rev_60m_nonpositive": r60_nonpos,
            "gross_15m_eur_mw": float(frame["gross_15m_eur_mw"].sum()),
            "gross_60m_eur_mw": float(frame["gross_60m_eur_mw"].sum()),
            "wear_15m_eur_mw": float(frame["wear_15m_eur_mw"].sum()),
            "wear_60m_eur_mw": float(frame["wear_60m_eur_mw"].sum()),
            "efc_15m": float(frame["efc_15m"].sum()),
            "efc_60m": float(frame["efc_60m"].sum()),
            "days": int(frame["days"].sum()),
            "steps_15m": int(frame["steps_15m"].sum()),
            "steps_60m": int(frame["steps_60m"].sum()),
        }

    agg_rows: list[dict[str, Any]] = []
    for (strategy, reg_name), grp in ddf.groupby(["strategy", "regime"], sort=False):
        agg_rows.append(_agg_block(grp, "Q4_2025", "quarterly_summary", str(strategy), str(reg_name)))
        for m_str, m_grp in grp.groupby("month", sort=True):
            agg_rows.append(_agg_block(m_grp, str(m_str), "monthly", str(strategy), str(reg_name)))

    out = pd.concat([pd.DataFrame(agg_rows), ddf], ignore_index=True)
    return out.drop(columns=["month"])


def _compute_failure_matrix(
    daily_rolling: pd.DataFrame,
    failure_threshold: float,
) -> pd.DataFrame:
    """Compute monthly, seasonal, weekday/weekend, and weather regime capture & failure flags."""
    rows: list[dict[str, Any]] = []
    slices: list[tuple[str, str, pd.Series]] = []

    for m in range(1, 13):
        slices.append(("monthly", _MONTH_LABELS[m], daily_rolling["month"] == m))
    for season in ("Winter", "Spring", "Summer", "Autumn"):
        slices.append(("seasonal", season, daily_rolling["season"] == season))
    slices.append(("day_type", "Weekday", ~daily_rolling["is_weekend"]))
    slices.append(("day_type", "Weekend", daily_rolling["is_weekend"]))
    for wr in ("PV Deep Negative", "Winter Dunkelflaute Spike", "Normal Low-Vol"):
        slices.append(("weather_regime", wr, daily_rolling["weather_regime"] == wr))

    for reg_name in ("realistic", "ideal"):
        reg_df = daily_rolling.loc[daily_rolling["regime"] == reg_name]
        for slice_type, slice_val, mask in slices:
            sub = reg_df.loc[mask.loc[reg_df.index]]
            pf_net = float(sub.loc[sub["strategy"] == "perfect_foresight", "net_profit_eur"].sum())
            rq_net = float(sub.loc[sub["strategy"] == "rule_quantile", "net_profit_eur"].sum())
            days = int(sub.loc[sub["strategy"] == "perfect_foresight", "date"].nunique())
            for strat in ALL_STRATEGIES:
                s_net = float(sub.loc[sub["strategy"] == strat, "net_profit_eur"].sum())
                cap = (s_net / pf_net) if pf_net > 1e-6 else 0.0
                if strat == "perfect_foresight":
                    f65, f_rq = False, False
                else:
                    f65 = bool(cap < failure_threshold)
                    f_rq = bool(s_net < rq_net - 1e-6) if strat != "rule_quantile" else False
                rows.append(
                    {
                        "slice_type": slice_type,
                        "slice_value": slice_val,
                        "regime": reg_name,
                        "strategy": strat,
                        "days": days,
                        "net_eur": s_net,
                        "pf_net_eur": pf_net,
                        "capture_rate_vs_pf": cap,
                        "rule_quantile_net_eur": rq_net,
                        "flag_below_65pct": f65,
                        "flag_below_rule_quantile": f_rq,
                        "is_failure": bool(f65 or f_rq),
                    }
                )
    return pd.DataFrame(rows)


def _build_trader_postmortems(
    daily_rolling: pd.DataFrame,
    daily_fund: pd.DataFrame,
    ewa_weights: pd.DataFrame,
) -> dict[str, Any]:
    """Build Top 3 Best & Top 3 Worst/Failure days for Page 5 from realized 2025 ens_ewa (realistic)."""
    real_ewa = (
        daily_rolling.loc[(daily_rolling["regime"] == "realistic") & (daily_rolling["strategy"] == "ens_ewa")]
        .merge(
            daily_rolling.loc[(daily_rolling["regime"] == "realistic") & (daily_rolling["strategy"] == "stochastic_ewa"),
                              ["date", "net_profit_eur", "efc", "dominance_gap_eur"]],
            on="date",
            suffixes=("", "_stoch"),
        )
        .merge(daily_fund, on=["date", "month", "season", "day_of_week", "is_weekend", "weather_regime",
                               "price_min_eur_mwh", "price_max_eur_mwh", "price_spread_eur_mwh", "neg_price_hours"])
        .merge(ewa_weights[["date", "w_lear_short", "w_lear_long", "w_lgbm", "p90_p10_spread_eur_mwh", "expert_std_mean_eur_mwh"]],
               on="date")
    )
    real_ewa["capture_vs_pf_matched"] = np.where(
        real_ewa["pf_matched_net_profit_eur"] > 1.0,
        real_ewa["net_profit_eur"] / real_ewa["pf_matched_net_profit_eur"],
        0.0,
    )

    best_df = real_ewa.sort_values("net_profit_eur", ascending=False).head(3)
    worst_df = real_ewa.sort_values("dominance_gap_eur", ascending=False).head(3)

    def _entry(row: pd.Series, category: str, rank: int) -> dict[str, Any]:
        date_str = str(row["date"])
        net_e = float(row["net_profit_eur"])
        tot_e = float(row["total_value_eur"])
        net_s = float(row["net_profit_eur_stoch"])
        pf_m = float(row["pf_matched_net_profit_eur"])
        pf_tot = float(row["pf_matched_total_value_eur"])
        gap = float(row["dominance_gap_eur"])
        spread = float(row["price_spread_eur_mwh"])
        p_min = float(row["price_min_eur_mwh"])
        p_max = float(row["price_max_eur_mwh"])
        neg_h = int(row["neg_price_hours"])
        solar = float(row["solar_mw_mean"])
        wind = float(row["wind_total_mw_mean"])
        load = float(row["load_forecast_mw_mean"])
        res_load = float(row["residual_load_mw_mean"])
        conf = float(row["confidence_score"])
        exp_std = float(row["expert_std_mean_eur_mwh"])
        p_band = float(row["p90_p10_spread_eur_mwh"])
        efc_e = float(row["efc"])
        efc_s = float(row["efc_stoch"])
        regime_lbl = str(row["weather_regime"])

        if category == "best":
            commentary = (
                f"Captured {net_e:,.0f} EUR/MW net cash ({100.0 * net_e / max(pf_m, 1e-6):.1f}% of matched-SOC PF "
                f"cash {pf_m:,.0f} EUR; total value incl. terminal SOC delta {tot_e:,.0f} vs {pf_tot:,.0f} EUR, "
                f"gap {gap:,.0f} EUR) during a {regime_lbl} session with a {spread:,.1f} EUR/MWh intraday spread "
                f"({p_min:,.1f} to {p_max:,.1f} EUR/MWh, {neg_h} negative hours). Mean solar {solar:,.0f} MW, "
                f"wind {wind:,.0f} MW, and load {load:,.0f} MW produced {res_load:,.0f} MW residual load. "
                f"Deterministic ens_ewa ran {efc_e:.2f} EFC vs stochastic CVaR80 {net_s:,.0f} EUR ({efc_s:.2f} EFC) "
                f"at causal confidence {conf:.1f}/100."
            )
            headline = f"{regime_lbl}: +{net_e:,.0f} EUR/MW ({spread:,.0f} EUR/MWh spread)"
        else:
            commentary = (
                f"Left {gap:,.0f} EUR/MW total value (incl. terminal SOC delta) on the table vs matched-SOC PF "
                f"({tot_e:,.0f} vs {pf_tot:,.0f} EUR; cash net {net_e:,.0f} vs {pf_m:,.0f} EUR, efc={efc_e:.2f}) "
                f"on a {regime_lbl} day spanning {p_min:,.1f} to {p_max:,.1f} EUR/MWh "
                f"(spread {spread:,.1f} EUR/MWh, {neg_h} negative hours). Fundamentals averaged solar {solar:,.0f} MW, "
                f"wind {wind:,.0f} MW, load {load:,.0f} MW (residual {res_load:,.0f} MW). "
                f"Causal uncertainty flagged P90-P10 width {p_band:,.1f} EUR/MWh and expert disagreement std "
                f"{round(exp_std, 2):,.2f} EUR/MWh (confidence {conf:.1f}/100); CVaR80 stochastic_ewa delivered {net_s:,.0f} EUR "
                f"cash at {efc_s:.2f} EFC."
            )
            headline = f"Shortfall {gap:,.0f} EUR/MW vs matched PF ({regime_lbl})"

        return {
            "category": category,
            "rank": rank,
            "date": date_str,
            "headline": headline,
            "weather_regime": regime_lbl,
            "season": str(row["season"]),
            "ens_ewa_net_eur": round(net_e, 2),
            "ens_ewa_total_value_eur": round(tot_e, 2),
            "stochastic_ewa_net_eur": round(net_s, 2),
            "pf_matched_net_eur": round(pf_m, 2),
            "pf_matched_total_value_eur": round(pf_tot, 2),
            "shortfall_vs_pf_matched_eur": round(gap, 2),
            "capture_vs_pf_matched_pct": round(100.0 * net_e / pf_m, 2) if pf_m > 1.0 else 0.0,
            "ens_ewa_efc": round(efc_e, 3),
            "stochastic_ewa_efc": round(efc_s, 3),
            "price_min_eur_mwh": round(p_min, 2),
            "price_max_eur_mwh": round(p_max, 2),
            "price_spread_eur_mwh": round(spread, 2),
            "neg_price_hours": neg_h,
            "solar_mw_mean": round(solar, 1),
            "wind_onshore_mw_mean": round(float(row["wind_onshore_mw_mean"]), 1),
            "wind_offshore_mw_mean": round(float(row["wind_offshore_mw_mean"]), 1),
            "wind_total_mw_mean": round(wind, 1),
            "load_forecast_mw_mean": round(load, 1),
            "residual_load_mw_mean": round(res_load, 1),
            "confidence_score": round(conf, 2),
            "p90_p10_spread_eur_mwh": round(p_band, 2),
            "expert_std_mean_eur_mwh": round(exp_std, 2),
            "ewa_weights": {
                "lear_short": round(float(row["w_lear_short"]), 4),
                "lear_long": round(float(row["w_lear_long"]), 4),
                "lgbm": round(float(row["w_lgbm"]), 4),
            },
            "trader_commentary": commentary,
        }

    return {
        "strategy_focus": "ens_ewa",
        "regime": "realistic",
        "year": 2025,
        "selection_note": (
            "Top 3 best days ranked by realized ens_ewa net profit (EUR/MW/day); "
            "Top 3 worst/failure days ranked by largest matched-SOC PF shortfall (EUR/MW/day). "
            "All values verified from data/processed/daily_dispatch_2025_de.parquet."
        ),
        "best_days": [_entry(r, "best", i + 1) for i, (_, r) in enumerate(best_df.iterrows())],
        "worst_failure_days": [_entry(r, "worst_failure", i + 1) for i, (_, r) in enumerate(worst_df.iterrows())],
    }


def _evaluate_hypotheses(
    annual_df: pd.DataFrame,
    q4_df: pd.DataFrame,
    frontier_df: pd.DataFrame,
) -> pd.DataFrame:
    """Evaluate exact falsifiable H1-H4 verdicts honestly without post-hoc retuning."""
    real = annual_df.loc[(annual_df["regime"] == "realistic") & (annual_df["horizon_mode"] == "rolling")].set_index("strategy")

    # H1: split-physical models (lear_long, lgbm, ens_ewa) beat BOTH naive and lear_vanilla on realistic capture rate
    cap_naive = float(real.loc["naive", "capture_rate_vs_pf"])
    cap_van = float(real.loc["lear_vanilla", "capture_rate_vs_pf"])
    cap_floor = max(cap_naive, cap_van)
    split_caps = {s: float(real.loc[s, "capture_rate_vs_pf"]) for s in ("lear_long", "lgbm", "ens_ewa")}
    h1_wins = sum(1 for v in split_caps.values() if v > cap_floor)
    h1_verdict = "PASS" if h1_wins == 3 else ("MIXED" if h1_wins >= 1 else "FAIL")
    h1_summary = (
        f"{h1_wins}/3 split-physical models beat both naive ({100*cap_naive:.2f}%) and merged lear_vanilla "
        f"({100*cap_van:.2f}%) on realistic capture rate: lear_long={100*split_caps['lear_long']:.2f}%, "
        f"lgbm={100*split_caps['lgbm']:.2f}%, ens_ewa={100*split_caps['ens_ewa']:.2f}%."
    )

    # H2: lgbm and ens_ewa beat lear_short, lear_long, and ens_equal on realistic net revenue
    rev_short = float(real.loc["lear_short", "net_revenue_eur_mw_yr"])
    rev_long = float(real.loc["lear_long", "net_revenue_eur_mw_yr"])
    rev_eq = float(real.loc["ens_equal", "net_revenue_eur_mw_yr"])
    rev_lgbm = float(real.loc["lgbm", "net_revenue_eur_mw_yr"])
    rev_ewa = float(real.loc["ens_ewa", "net_revenue_eur_mw_yr"])
    h2_bench = max(rev_short, rev_long, rev_eq)
    lgbm_beats = rev_lgbm > h2_bench
    ewa_beats = rev_ewa > h2_bench
    h2_verdict = "PASS" if (lgbm_beats and ewa_beats) else ("MIXED" if (lgbm_beats or ewa_beats) else "FAIL")
    h2_summary = (
        f"ens_ewa={rev_ewa:,.0f}, lgbm={rev_lgbm:,.0f} vs lear_short={rev_short:,.0f}, "
        f"lear_long={rev_long:,.0f}, ens_equal={rev_eq:,.0f} EUR/MW/yr (realistic)."
    )

    # H3: stochastic_ewa CVaR80 vs deterministic ens_ewa (realistic: revenue lift OR meaningful cycle cut)
    rev_st = float(real.loc["stochastic_ewa", "net_revenue_eur_mw_yr"])
    efc_ewa = float(real.loc["ens_ewa", "efc"])
    efc_st = float(real.loc["stochastic_ewa", "efc"])
    d_rev = rev_st - rev_ewa
    d_efc_pct = 100.0 * (efc_st - efc_ewa) / efc_ewa if efc_ewa > 0 else 0.0
    if d_rev > 0.0:
        h3_verdict = "PASS"
    elif d_efc_pct <= -5.0 and (rev_st / rev_ewa) >= 0.98:
        h3_verdict = "PASS"
    elif d_efc_pct <= -5.0:
        h3_verdict = "MIXED"
    else:
        h3_verdict = "FAIL"
    h3_summary = (
        f"stochastic_ewa={rev_st:,.0f} EUR/MW/yr ({efc_st:.1f} EFC) vs ens_ewa={rev_ewa:,.0f} EUR/MW/yr "
        f"({efc_ewa:.1f} EFC): delta_rev={d_rev:+,.0f} EUR ({100*d_rev/rev_ewa:+.2f}%), "
        f"delta_EFC={d_efc_pct:+.2f}%."
    )

    # H4a: Q4 2025 15m vs 60m PF upper bound uplift > 5% (realistic primary; report D-1 persistence alongside)
    q_sum = q4_df.loc[q4_df["granularity"] == "quarterly_summary"]
    pf_r = q_sum.loc[(q_sum["strategy"] == "perfect_foresight") & (q_sum["regime"] == "realistic")].iloc[0]
    ps_r = q_sum.loc[(q_sum["strategy"] == "d1_persistence") & (q_sum["regime"] == "realistic")].iloc[0]
    pf_up_pct = float(pf_r["uplift_pct"])
    ps_up_pct = float(ps_r["uplift_pct"])
    h4a_verdict = "PASS" if pf_up_pct > 5.0 else "FAIL"
    h4a_summary = (
        f"Realistic Q4 15m vs 60m PF upper bound: {pf_r['rev_15m_eur_mw']:,.0f} vs {pf_r['rev_60m_eur_mw']:,.0f} EUR/MW "
        f"({pf_up_pct:+.2f}%); D-1 persistence lower bound: {ps_r['rev_15m_eur_mw']:,.0f} vs "
        f"{ps_r['rev_60m_eur_mw']:,.0f} EUR/MW ({ps_up_pct:+.2f}%)."
    )

    # H4b: under c_deg=20 EUR/MWh (RTE=0.85), relaxing max_daily_cycles 1.0 -> 1.5 -> 2.0 raises net profit
    f20 = frontier_df.loc[frontier_df["c_deg_eur_mwh"] == 20.0]
    pf20 = f20.loc[f20["strategy"] == "perfect_foresight"].set_index("max_daily_cycles")["net_revenue_eur_mw_yr"]
    ew20 = f20.loc[f20["strategy"] == "ens_ewa"].set_index("max_daily_cycles")["net_revenue_eur_mw_yr"]
    pf_inc = float(pf20.loc[1.5]) > float(pf20.loc[1.0]) and float(pf20.loc[2.0]) > float(pf20.loc[1.5])
    ew_inc = float(ew20.loc[1.5]) > float(ew20.loc[1.0]) and float(ew20.loc[2.0]) > float(ew20.loc[1.5])
    if pf_inc and ew_inc:
        h4b_verdict = "PASS"
    elif pf_inc or ew_inc:
        h4b_verdict = "MIXED"
    else:
        h4b_verdict = "FAIL"
    h4b_summary = (
        f"c_deg=20 EUR/MWh: PF 1.0/1.5/2.0={pf20.loc[1.0]:,.0f}/{pf20.loc[1.5]:,.0f}/{pf20.loc[2.0]:,.0f}; "
        f"ens_ewa 1.0/1.5/2.0={ew20.loc[1.0]:,.0f}/{ew20.loc[1.5]:,.0f}/{ew20.loc[2.0]:,.0f} EUR/MW/yr."
    )

    return pd.DataFrame(
        [
            {
                "hypothesis_id": "H1",
                "short_name": "German Physical Fundamentals Lift",
                "metric": "realistic_capture_rate_vs_pf_pct",
                "verdict": h1_verdict,
                "primary_value": 100.0 * split_caps["ens_ewa"],
                "benchmark_value": 100.0 * cap_floor,
                "delta_value": 100.0 * (split_caps["ens_ewa"] - cap_floor),
                "unit": "%",
                "summary": h1_summary,
            },
            {
                "hypothesis_id": "H2",
                "short_name": "Forecast Combination Paradox",
                "metric": "realistic_net_revenue_eur_mw_yr",
                "verdict": h2_verdict,
                "primary_value": rev_ewa,
                "benchmark_value": h2_bench,
                "delta_value": rev_ewa - h2_bench,
                "unit": "EUR/MW/yr",
                "summary": h2_summary,
            },
            {
                "hypothesis_id": "H3",
                "short_name": "CVaR80 Stochastic vs Deterministic",
                "metric": "delta_net_revenue_eur_mw_yr",
                "verdict": h3_verdict,
                "primary_value": rev_st,
                "benchmark_value": rev_ewa,
                "delta_value": d_rev,
                "unit": "EUR/MW/yr",
                "summary": h3_summary,
            },
            {
                "hypothesis_id": "H4a",
                "short_name": "Q4 2025 SDAC 15-min MTU Uplift",
                "metric": "pf_realistic_uplift_pct",
                "verdict": h4a_verdict,
                "primary_value": pf_up_pct,
                "benchmark_value": 5.0,
                "delta_value": pf_up_pct - 5.0,
                "unit": "%",
                "summary": h4a_summary,
            },
            {
                "hypothesis_id": "H4b",
                "short_name": "Cycling Headroom at c_deg=20",
                "metric": "net_revenue_gain_1.0_to_2.0_eur_mw_yr",
                "verdict": h4b_verdict,
                "primary_value": float(ew20.loc[2.0]),
                "benchmark_value": float(ew20.loc[1.0]),
                "delta_value": float(ew20.loc[2.0] - ew20.loc[1.0]),
                "unit": "EUR/MW/yr",
                "summary": h4b_summary,
            },
        ]
    )


def _write_kpis_fixed_point(proc_dir: Path, payload: dict[str, Any], max_iters: int = 8) -> dict[str, Any]:
    """Converge ``kpis_summary.json`` so total bytes match ``st_size`` sum to the exact byte."""
    kpis_path = proc_dir / "kpis_summary.json"
    other_files = sorted(
        p for p in proc_dir.iterdir()
        if p.is_file() and p.name != "kpis_summary.json" and not p.name.endswith((".tmp", ".part"))
    )
    other_bytes = {p.name: int(p.stat().st_size) for p in other_files}
    other_sum = sum(other_bytes.values())

    # Initial placeholder estimate
    self_est = 0
    for _ in range(max_iters):
        payload["storage_budget"]["file_bytes"] = {**other_bytes, "kpis_summary.json": self_est}
        payload["storage_budget"]["kpis_summary_bytes"] = self_est
        payload["storage_budget"]["data_processed_total_bytes"] = other_sum + self_est
        payload["storage_budget"]["data_processed_total_mb"] = round((other_sum + self_est) / (1024 * 1024), 4)
        _atomic_write_json(payload, kpis_path)
        actual_self = int(kpis_path.stat().st_size)
        if actual_self == self_est:
            actual_total = sum(
                p.stat().st_size for p in proc_dir.iterdir() if p.is_file() and not p.name.endswith((".tmp", ".part"))
            )
            if actual_total != payload["storage_budget"]["data_processed_total_bytes"]:
                raise RuntimeError("Byte parity mismatch after fixed-point convergence.")
            return payload
        self_est = actual_self
    raise RuntimeError("kpis_summary.json failed to converge to an exact fixed-point byte size.")


def run_pipeline(
    recompute_forecasts: bool = False,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the full verified 2025 optimization & reporting pipeline."""
    t0 = time.perf_counter()
    root = (REPO_ROOT if base_dir is None else Path(base_dir)).resolve()
    config = load_config(resolve_within_repo("config.yaml", base_dir=root))
    lock_sha = verify_oos_lock(config, require_frozen=True)
    benchmarks = load_benchmarks(resolve_within_repo("config/benchmarks_de.yaml", base_dir=root))

    raw_dir = resolve_within_repo(config["data"]["raw_dir"], base_dir=root)
    proc_dir = resolve_within_repo(config["data"]["processed_dir"], base_dir=root)

    panel = pd.read_parquet(proc_dir / "panel_de.parquet")
    prices_15m = pd.read_parquet(proc_dir / "prices_15m_q4_2025_de.parquet")
    forecasts_2024 = pd.read_parquet(raw_dir / "forecasts_2024_de.parquet")

    fc_path = proc_dir / "forecasts_de.parquet"
    ewa_path = proc_dir / "ewa_weights_de.parquet"
    dm_path = proc_dir / "dm_matrix_de.parquet"
    if recompute_forecasts or not (fc_path.exists() and ewa_path.exists() and dm_path.exists()):
        arena_out = run_forecasting_arena(panel, config, forecasts_2024_df=forecasts_2024, save_outputs=True, base_dir=root)
        forecasts_2025 = arena_out["forecasts_2025"]
        ewa_weights = arena_out["ewa_weights_2025"]
        forecast_source = "recomputed"
    else:
        forecasts_2025 = pd.read_parquet(fc_path)
        ewa_weights = pd.read_parquet(ewa_path)
        forecast_source = "cached"

    fc_cfg = config["forecasting"]
    bat_cfg = config["battery"]
    opt_cfg = config["optimization"]
    power_mw = float(bat_cfg["power_mw"])
    energy_mwh = float(bat_cfg["energy_mwh"])
    soc_init_base = float(bat_cfg["soc_init"])
    default_cycles = float(bat_cfg["max_daily_cycles"])
    regimes: dict[str, dict[str, Any]] = bat_cfg["regimes"]
    v_end_days = int(opt_cfg["terminal_value_lookback_days"])
    rule_days = int(opt_cfg["rule_quantile_lookback_days"])
    q_low = float(opt_cfg["rule_quantile_low"])
    q_high = float(opt_cfg["rule_quantile_high"])
    cvar_alpha = float(opt_cfg["cvar_alpha"])
    cvar_beta = float(opt_cfg["cvar_beta"])
    failure_thresh = float(opt_cfg["failure_capture_threshold"])

    # Warm-started strictly causal 20-scenario pool (uses <= D-1 60d residuals from 2024+2025)
    scenarios_2025 = build_scenario_pool(
        forecasts_2024=forecasts_2024,
        forecasts_2025=forecasts_2025,
        residual_window_days=int(fc_cfg["residual_window_days"]),
        n_scenarios=int(fc_cfg["n_scenarios"]),
        random_state=int(fc_cfg["lgbm_params"]["random_state"]),
    )

    fc25 = forecasts_2025.sort_values("timestamp_de").reset_index(drop=True)
    dates_2025 = sorted(fc25["date"].unique().tolist())
    assert len(dates_2025) == 365 and len(fc25) == 8760
    real_mat = fc25["price_da_eur_mwh"].to_numpy(dtype=np.float64).reshape(365, 24)
    v_ends_2025, prior_7d_2025 = _build_causal_lookbacks(panel, dates_2025, v_end_days=v_end_days, rule_days=rule_days)

    panel_2025 = panel.loc[panel["year"] == 2025].sort_values("timestamp_de").reset_index(drop=True)
    daily_fund = _build_daily_fundamentals(panel_2025)
    conf_by_date = ewa_weights.set_index("date")["confidence_score"].to_dict()

    # Reusable persistent Pyomo + appsi_highs solvers
    det_solver = DeterministicBESSSolver(power_mw=power_mw, energy_mwh=energy_mwh, n_steps=24, dt_hours=1.0)
    stoch_solver = StochasticCVaRSolver(
        power_mw=power_mw,
        energy_mwh=energy_mwh,
        n_steps=24,
        n_scenarios=int(fc_cfg["n_scenarios"]),
        dt_hours=1.0,
        alpha=cvar_alpha,
        beta=cvar_beta,
    )

    # Precompute point-forecast metrics (zero NaNs; degenerate [y, y, y] pinball for point models)
    y_true_2025 = fc25["price_da_eur_mwh"].to_numpy(dtype=np.float64)
    y_naive_2025 = fc25["naive"].to_numpy(dtype=np.float64)
    ens_band_pinball = mean_pinball_loss(
        y_true_2025,
        fc25["p10_eur_mwh"].to_numpy(dtype=np.float64),
        fc25["p50_eur_mwh"].to_numpy(dtype=np.float64),
        fc25["p90_eur_mwh"].to_numpy(dtype=np.float64),
    )
    fc_metrics_map: dict[str, dict[str, float]] = {}
    for m_name in MODEL_NAMES:
        yp = fc25[m_name].to_numpy(dtype=np.float64)
        met = compute_forecast_metrics(y_true_2025, yp, y_naive=y_naive_2025)
        fc_metrics_map[m_name] = {
            "mae": met["mae"],
            "rmse": met["rmse"],
            "rmae": met["rmae"],
            "spread_mae": met["spread_mae"],
            "pinball_q50": met["pinball_q50"],
            "pinball_band": ens_band_pinball if m_name == "ens_ewa" else met["pinball_q50"],
        }

    # Run all 10 strategies x 2 regimes x 2 horizon modes
    annual_rows: list[dict[str, Any]] = []
    daily_frames: list[pd.DataFrame] = []
    hourly_frames: list[pd.DataFrame] = []
    total_dominance_violations = 0
    pf_cache: dict[tuple[Any, ...], tuple[float, float]] = {}

    for horizon_mode in ("rolling", "daily_reset"):
        daily_reset = horizon_mode == "daily_reset"
        for reg_name in ("realistic", "ideal"):
            rcfg = regimes[reg_name]
            rte = float(rcfg["round_trip_efficiency"])
            c_deg = float(rcfg["c_deg_eur_mwh"])
            tb = float(rcfg["tie_breaker_eur_mwh"])

            strat_daily_cache: dict[str, pd.DataFrame] = {}
            for strat in ALL_STRATEGIES:
                if strat == "perfect_foresight":
                    fc_mat = real_mat
                    scen_arg, prior_arg = None, None
                elif strat == "stochastic_ewa":
                    fc_mat = None
                    scen_arg, prior_arg = scenarios_2025, None
                elif strat == "rule_quantile":
                    fc_mat = y_naive_2025.reshape(365, 24)
                    scen_arg, prior_arg = None, prior_7d_2025
                else:
                    fc_mat = fc25[strat].to_numpy(dtype=np.float64).reshape(365, 24)
                    scen_arg, prior_arg = None, None

                res = run_rolling_strategy(
                    dates=dates_2025,
                    realized_prices=real_mat,
                    forecast_prices=fc_mat,
                    v_end_values=v_ends_2025,
                    rte=rte,
                    c_deg_eur_mwh=c_deg,
                    max_daily_cycles=default_cycles,
                    tie_breaker_eur_mwh=tb,
                    power_mw=power_mw,
                    energy_mwh=energy_mwh,
                    soc_init=soc_init_base,
                    daily_reset=daily_reset,
                    scenarios_by_date=scen_arg,
                    cvar_alpha=cvar_alpha,
                    cvar_beta=cvar_beta,
                    prior_7d_by_date=prior_arg,
                    q_low=q_low,
                    q_high=q_high,
                    det_solver=det_solver,
                    pf_solver=det_solver,
                    stoch_solver=stoch_solver,
                    pf_cache=pf_cache,
                )
                d_df = res["daily"].merge(
                    daily_fund[["date", "month", "season", "day_of_week", "is_weekend", "weather_regime",
                                "price_min_eur_mwh", "price_max_eur_mwh", "price_spread_eur_mwh", "neg_price_hours"]],
                    on="date",
                )
                d_df["strategy"] = strat
                d_df["regime"] = reg_name
                d_df["horizon_mode"] = horizon_mode
                d_df["confidence_score"] = d_df["date"].map(conf_by_date).astype(np.float64)
                violations = int(d_df["dominance_violation"].sum())
                total_dominance_violations += violations
                if violations > 0:
                    raise RuntimeError(
                        f"Matched-SOC dominance violation detected: {strat}/{reg_name}/{horizon_mode} ({violations})"
                    )
                strat_daily_cache[strat] = d_df
                daily_frames.append(d_df)

                if horizon_mode == "rolling" and strat in KEY_HOURLY_STRATEGIES:
                    h_df = res["hourly"].copy()
                    h_df["timestamp_de"] = fc25["timestamp_de"].to_numpy()
                    h_df["strategy"] = strat
                    h_df["regime"] = reg_name
                    h_df["p10_eur_mwh"] = fc25["p10_eur_mwh"].to_numpy(dtype=np.float64)
                    h_df["p50_eur_mwh"] = fc25["p50_eur_mwh"].to_numpy(dtype=np.float64)
                    h_df["p90_eur_mwh"] = fc25["p90_eur_mwh"].to_numpy(dtype=np.float64)
                    h_df["confidence_score"] = fc25["confidence_score"].to_numpy(dtype=np.float64)
                    hourly_frames.append(h_df)

            pf_annual_net = float(strat_daily_cache["perfect_foresight"]["net_profit_eur"].sum())
            for strat in ALL_STRATEGIES:
                d_df = strat_daily_cache[strat]
                net_yr = float(d_df["net_profit_eur"].sum())
                gross_yr = float(d_df["gross_da_eur"].sum())
                wear_yr = float(d_df["wear_cost_eur"].sum())
                efc_yr = float(d_df["efc"].sum())
                if efc_yr > 365.0 * default_cycles + 1e-4:
                    raise RuntimeError(f"Annual EFC cap exceeded for {strat}/{reg_name}/{horizon_mode}: {efc_yr}")
                # Year-end vs year-start SOC value at final causal v_end
                soc_delta_eur = float(v_ends_2025[-1]) * energy_mwh * (
                    float(d_df["soc_end"].iloc[-1]) - float(d_df["soc_init"].iloc[0])
                )
                if strat == "perfect_foresight":
                    fmet = {"mae": 0.0, "rmse": 0.0, "rmae": 0.0, "spread_mae": 0.0, "pinball_q50": 0.0, "pinball_band": 0.0}
                    metric_scope = "oracle"
                    has_band = False
                elif strat == "stochastic_ewa":
                    fmet = fc_metrics_map["ens_ewa"]
                    metric_scope = "scenario_ewa_band"
                    has_band = True
                elif strat == "rule_quantile":
                    fmet = fc_metrics_map["naive"]
                    metric_scope = "heuristic_rule_naive_signal"
                    has_band = False
                else:
                    fmet = fc_metrics_map[strat]
                    metric_scope = "point_plus_residual_band" if strat == "ens_ewa" else "point_forecast"
                    has_band = strat == "ens_ewa"

                annual_rows.append(
                    {
                        "strategy": strat,
                        "regime": reg_name,
                        "horizon_mode": horizon_mode,
                        "rte": float(rte),
                        "c_deg_eur_mwh": float(c_deg),
                        "max_daily_cycles": float(default_cycles),
                        "net_revenue_eur_mw_yr": net_yr,
                        "gross_da_eur_mw_yr": gross_yr,
                        "wear_cost_eur_mw_yr": wear_yr,
                        "terminal_soc_end": float(d_df["soc_end"].iloc[-1]),
                        "terminal_soc_adj_eur": soc_delta_eur,
                        "total_value_eur_mw_yr": net_yr + soc_delta_eur,
                        "capture_rate_vs_pf": net_yr / pf_annual_net if pf_annual_net > 0 else 0.0,
                        "efc": efc_yr,
                        "mean_daily_cycles": efc_yr / 365.0,
                        "mae_eur_mwh": float(fmet["mae"]),
                        "rmse_eur_mwh": float(fmet["rmse"]),
                        "rmae": float(fmet["rmae"]),
                        "spread_mae_eur_mwh": float(fmet["spread_mae"]),
                        "pinball_q50_eur_mwh": float(fmet["pinball_q50"]),
                        "pinball_band_eur_mwh": float(fmet["pinball_band"]),
                        "has_probabilistic_band": bool(has_band),
                        "metric_scope": metric_scope,
                        "daily_dominance_violations": int(d_df["dominance_violation"].sum()),
                    }
                )

    annual_df = pd.DataFrame(annual_rows)
    daily_df = pd.concat(daily_frames, ignore_index=True)
    hourly_df = pd.concat(hourly_frames, ignore_index=True)

    # Cycling frontier sensitivity grid (c_deg x max_daily_cycles as strict float64, realistic RTE=0.85)
    grid_cdeg = [float(x) for x in bat_cfg["sensitivity_grid"]["c_deg_eur_mwh"]]
    grid_cycles = [float(x) for x in bat_cfg["sensitivity_grid"]["max_daily_cycles"]]
    real_rte = float(regimes["realistic"]["round_trip_efficiency"])
    frontier_rows: list[dict[str, Any]] = []
    for c_deg_val in grid_cdeg:
        tb_val = 1e-4 if c_deg_val == 0.0 else 0.0
        for cyc_val in grid_cycles:
            pf_net_grid = 0.0
            cache_grid: list[dict[str, Any]] = []
            for strat in KEY_HOURLY_STRATEGIES:
                if strat == "perfect_foresight":
                    fc_mat, scen_arg, prior_arg = real_mat, None, None
                elif strat == "stochastic_ewa":
                    fc_mat, scen_arg, prior_arg = None, scenarios_2025, None
                elif strat == "rule_quantile":
                    fc_mat, scen_arg, prior_arg = y_naive_2025.reshape(365, 24), None, prior_7d_2025
                else:
                    fc_mat, scen_arg, prior_arg = fc25[strat].to_numpy(dtype=np.float64).reshape(365, 24), None, None

                res = run_rolling_strategy(
                    dates=dates_2025,
                    realized_prices=real_mat,
                    forecast_prices=fc_mat,
                    v_end_values=v_ends_2025,
                    rte=real_rte,
                    c_deg_eur_mwh=c_deg_val,
                    max_daily_cycles=cyc_val,
                    tie_breaker_eur_mwh=tb_val,
                    power_mw=power_mw,
                    energy_mwh=energy_mwh,
                    soc_init=soc_init_base,
                    daily_reset=False,
                    scenarios_by_date=scen_arg,
                    cvar_alpha=cvar_alpha,
                    cvar_beta=cvar_beta,
                    prior_7d_by_date=prior_arg,
                    q_low=q_low,
                    q_high=q_high,
                    det_solver=det_solver,
                    pf_solver=det_solver,
                    stoch_solver=stoch_solver,
                    pf_cache=pf_cache,
                )["daily"]
                net_g = float(res["net_profit_eur"].sum())
                gross_g = float(res["gross_da_eur"].sum())
                wear_g = float(res["wear_cost_eur"].sum())
                efc_g = float(res["efc"].sum())
                if int(res["dominance_violation"].sum()) > 0:
                    raise RuntimeError(
                        f"Cycling frontier dominance violation for {strat}/c_deg={c_deg_val}/cyc={cyc_val}"
                    )
                if efc_g > 365.0 * cyc_val + 1e-4:
                    raise RuntimeError(
                        f"Cycling frontier EFC cap exceeded for {strat}/c_deg={c_deg_val}/cyc={cyc_val}: {efc_g}"
                    )
                if strat == "perfect_foresight":
                    pf_net_grid = net_g
                cache_grid.append(
                    {
                        "strategy": strat,
                        "rte": float(real_rte),
                        "c_deg_eur_mwh": np.float64(c_deg_val),
                        "max_daily_cycles": np.float64(cyc_val),
                        "net_revenue_eur_mw_yr": net_g,
                        "gross_da_eur_mw_yr": gross_g,
                        "wear_cost_eur_mw_yr": wear_g,
                        "efc": efc_g,
                        "mean_daily_cycles": efc_g / 365.0,
                        "net_per_cycle_eur": net_g / efc_g if efc_g > 0 else 0.0,
                    }
                )
            for row in cache_grid:
                row["capture_rate_vs_pf"] = row["net_revenue_eur_mw_yr"] / pf_net_grid if pf_net_grid > 0 else 0.0
                frontier_rows.append(row)
    frontier_df = pd.DataFrame(frontier_rows)
    frontier_df["c_deg_eur_mwh"] = frontier_df["c_deg_eur_mwh"].astype(np.float64)
    frontier_df["max_daily_cycles"] = frontier_df["max_daily_cycles"].astype(np.float64)

    # 2024 vs 2025 structural market shift & EEG §51
    de_24_25_df = _compute_2024_vs_2025(
        panel=panel,
        regimes=regimes,
        power_mw=power_mw,
        energy_mwh=energy_mwh,
        max_daily_cycles=default_cycles,
        v_end_days=v_end_days,
        det_solver=det_solver,
    )

    # Q4 2025 native 15-min vs 60-min MTU uplift
    q4_uplift_df = _compute_q4_15m_uplift(
        panel=panel,
        prices_15m=prices_15m,
        regimes=regimes,
        power_mw=power_mw,
        energy_mwh=energy_mwh,
        max_daily_cycles=default_cycles,
        v_end_days=v_end_days,
        det_solver_24=det_solver,
    )

    # Failure matrix (rolling horizon)
    daily_rolling = daily_df.loc[daily_df["horizon_mode"] == "rolling"].reset_index(drop=True)
    failure_df = _compute_failure_matrix(daily_rolling, failure_threshold=failure_thresh)

    # Hypotheses verdicts (honest PASS / FAIL / MIXED)
    verdicts_df = _evaluate_hypotheses(annual_df, q4_uplift_df, frontier_df)

    # Trader post-mortems JSON
    postmortems = _build_trader_postmortems(daily_rolling, daily_fund, ewa_weights)

    # Check annual net revenue <= PF_annual_net_revenue for all strategies/regimes/modes
    annual_pf_checks: list[dict[str, Any]] = []
    for (reg_name, hm), grp in annual_df.groupby(["regime", "horizon_mode"], sort=False):
        pf_val = float(grp.loc[grp["strategy"] == "perfect_foresight", "net_revenue_eur_mw_yr"].iloc[0])
        max_non_pf = float(grp.loc[grp["strategy"] != "perfect_foresight", "net_revenue_eur_mw_yr"].max())
        at_or_below = bool(max_non_pf <= pf_val + 1e-4)
        if not at_or_below:
            raise RuntimeError(
                f"Annual non-PF exceeded PF for {reg_name}/{hm}: {max_non_pf:.2f} > {pf_val:.2f}"
            )
        annual_pf_checks.append(
            {
                "regime": str(reg_name),
                "horizon_mode": str(hm),
                "pf_net_eur_mw_yr": round(pf_val, 2),
                "best_non_pf_net_eur_mw_yr": round(max_non_pf, 2),
                "at_or_below_pf": at_or_below,
            }
        )

    # Persist all Parquets + JSON atomically
    _atomic_write_parquet(annual_df, proc_dir / "annual_performance_de.parquet")
    _atomic_write_parquet(daily_df, proc_dir / "daily_dispatch_2025_de.parquet")
    _atomic_write_parquet(hourly_df, proc_dir / "hourly_dispatch_2025_de.parquet")
    _atomic_write_parquet(frontier_df, proc_dir / "cycling_frontier_de.parquet")
    _atomic_write_parquet(de_24_25_df, proc_dir / "de_2024_vs_2025.parquet")
    _atomic_write_parquet(q4_uplift_df, proc_dir / "q4_15m_uplift_de.parquet")
    _atomic_write_parquet(failure_df, proc_dir / "failure_matrix_de.parquet")
    _atomic_write_parquet(verdicts_df, proc_dir / "hypotheses_verdicts.parquet")
    _atomic_write_json(postmortems, proc_dir / "trader_postmortems_de.json")

    elapsed = time.perf_counter() - t0
    roll_r = annual_df.loc[(annual_df["regime"] == "realistic") & (annual_df["horizon_mode"] == "rolling")].set_index("strategy")
    roll_i = annual_df.loc[(annual_df["regime"] == "ideal") & (annual_df["horizon_mode"] == "rolling")].set_index("strategy")
    q_sum = q4_uplift_df.loc[q4_uplift_df["granularity"] == "quarterly_summary"]
    q_daily = q4_uplift_df.loc[q4_uplift_df["granularity"] == "daily"]
    q_non_dst: list[dict[str, Any]] = []
    q_dst_rows: list[dict[str, Any]] = []
    for (strat_q, reg_q), grp_q in q_daily.groupby(["strategy", "regime"], sort=False):
        nd_q = grp_q.loc[grp_q["period"] != "2025-10-26"]
        r15_nd = float(nd_q["rev_15m_eur_mw"].sum())
        r60_nd = float(nd_q["rev_60m_eur_mw"].sum())
        up_nd = r15_nd - r60_nd
        q_non_dst.append(
            {
                "strategy": str(strat_q),
                "regime": str(reg_q),
                "days": int(len(nd_q)),
                "rev_15m_eur_mw": round(r15_nd, 2),
                "rev_60m_eur_mw": round(r60_nd, 2),
                "uplift_eur_mw": round(up_nd, 2),
                "uplift_pct": round(0.0 if r60_nd <= 1e-6 else 100.0 * up_nd / r60_nd, 2),
            }
        )
        dst_r = grp_q.loc[grp_q["period"] == "2025-10-26"].iloc[0]
        q_dst_rows.append(
            {
                "strategy": str(strat_q),
                "regime": str(reg_q),
                "date": "2025-10-26",
                "steps_15m": int(dst_r["steps_15m"]),
                "steps_60m": int(dst_r["steps_60m"]),
                "rev_15m_eur_mw": round(float(dst_r["rev_15m_eur_mw"]), 2),
                "rev_60m_eur_mw": round(float(dst_r["rev_60m_eur_mw"]), 2),
                "uplift_eur_mw": round(float(dst_r["uplift_eur_mw"]), 2),
            }
        )
    ann_24_25 = de_24_25_df.loc[de_24_25_df["period"] == "Annual"].set_index("year")

    kpis_payload: dict[str, Any] = {
        "project": str(config["project"]["name"]),
        "bidding_zone": str(config["project"]["bidding_zone"]),
        "currency": str(config["project"]["currency"]),
        "oos_year": int(fc_cfg["oos_test_year"]),
        "forecast_source": forecast_source,
        "oos_lock": {
            "status": str(config["oos_lock"]["status"]),
            "sha256": lock_sha,
        },
        "battery": {
            "power_mw": power_mw,
            "energy_mwh": energy_mwh,
            "default_max_daily_cycles": default_cycles,
            "regimes": regimes,
        },
        "headline_kpis": {
            "realistic": {
                "pf_net_eur_mw_yr": round(float(roll_r.loc["perfect_foresight", "net_revenue_eur_mw_yr"]), 2),
                "ens_ewa_net_eur_mw_yr": round(float(roll_r.loc["ens_ewa", "net_revenue_eur_mw_yr"]), 2),
                "ens_ewa_capture_pct": round(100.0 * float(roll_r.loc["ens_ewa", "capture_rate_vs_pf"]), 2),
                "ens_ewa_efc": round(float(roll_r.loc["ens_ewa", "efc"]), 2),
                "stochastic_ewa_net_eur_mw_yr": round(float(roll_r.loc["stochastic_ewa", "net_revenue_eur_mw_yr"]), 2),
                "stochastic_ewa_capture_pct": round(100.0 * float(roll_r.loc["stochastic_ewa", "capture_rate_vs_pf"]), 2),
                "stochastic_ewa_efc": round(float(roll_r.loc["stochastic_ewa", "efc"]), 2),
                "lear_long_net_eur_mw_yr": round(float(roll_r.loc["lear_long", "net_revenue_eur_mw_yr"]), 2),
                "lear_vanilla_net_eur_mw_yr": round(float(roll_r.loc["lear_vanilla", "net_revenue_eur_mw_yr"]), 2),
                "lgbm_net_eur_mw_yr": round(float(roll_r.loc["lgbm", "net_revenue_eur_mw_yr"]), 2),
                "rule_quantile_net_eur_mw_yr": round(float(roll_r.loc["rule_quantile", "net_revenue_eur_mw_yr"]), 2),
                "naive_net_eur_mw_yr": round(float(roll_r.loc["naive", "net_revenue_eur_mw_yr"]), 2),
            },
            "ideal": {
                "pf_net_eur_mw_yr": round(float(roll_i.loc["perfect_foresight", "net_revenue_eur_mw_yr"]), 2),
                "ens_ewa_net_eur_mw_yr": round(float(roll_i.loc["ens_ewa", "net_revenue_eur_mw_yr"]), 2),
                "ens_ewa_capture_pct": round(100.0 * float(roll_i.loc["ens_ewa", "capture_rate_vs_pf"]), 2),
                "ens_ewa_efc": round(float(roll_i.loc["ens_ewa", "efc"]), 2),
                "stochastic_ewa_net_eur_mw_yr": round(float(roll_i.loc["stochastic_ewa", "net_revenue_eur_mw_yr"]), 2),
                "stochastic_ewa_capture_pct": round(100.0 * float(roll_i.loc["stochastic_ewa", "capture_rate_vs_pf"]), 2),
                "stochastic_ewa_efc": round(float(roll_i.loc["stochastic_ewa", "efc"]), 2),
            },
            "ens_ewa_mae_eur_mwh": round(float(fc_metrics_map["ens_ewa"]["mae"]), 4),
            "ens_ewa_rmae": round(float(fc_metrics_map["ens_ewa"]["rmae"]), 4),
            "ens_ewa_pinball_band_eur_mwh": round(float(ens_band_pinball), 4),
        },
        "h1_h4_verdicts": verdicts_df.to_dict(orient="records"),
        "q4_15m_summary": q_sum.to_dict(orient="records"),
        "q4_15m_uplift": {
            "non_dst_91d_summary": q_non_dst,
            "dst_2025_10_26_rows": q_dst_rows,
            "daily_rev_60m_nonpositive_count": int(q_daily["rev_60m_nonpositive"].sum()),
        },
        "de_2024_vs_2025_summary": {
            "2024": ann_24_25.loc[2024].to_dict(),
            "2025": ann_24_25.loc[2025].to_dict(),
        },
        "weather_regime_days_2025": {
            k: int(v) for k, v in daily_fund["weather_regime"].value_counts().sort_index().items()
        },
        "dominance_audit": {
            "daily_evaluations": int(len(daily_df)),
            "daily_dominance_violations": int(total_dominance_violations),
            "annual_pf_checks": annual_pf_checks,
        },
        "benchmarks_de": benchmarks,
        "pipeline_elapsed_seconds": round(elapsed, 2),
        "storage_budget": {
            "limit_bytes": 10 * 1024 * 1024,
            "data_processed_total_bytes": 0,
            "data_processed_total_mb": 0.0,
            "kpis_summary_bytes": 0,
            "file_bytes": {},
        },
    }

    kpis_final = _write_kpis_fixed_point(proc_dir, kpis_payload)
    total_b = int(kpis_final["storage_budget"]["data_processed_total_bytes"])
    if total_b >= 10 * 1024 * 1024:
        raise RuntimeError(f"data/processed/ exceeded 10 MB budget: {total_b:,} bytes")
    return kpis_final


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run full 2025 DE-LU BESS optimization pipeline.")
    parser.add_argument(
        "--recompute-forecasts",
        action="store_true",
        help="Re-run the 2025 7-model forecasting arena instead of reusing verified cached outputs.",
    )
    args = parser.parse_args(argv)
    kpis = run_pipeline(recompute_forecasts=args.recompute_forecasts)
    sb = kpis["storage_budget"]
    print(
        f"Pipeline OK in {kpis['pipeline_elapsed_seconds']:.2f}s | "
        f"OOS lock={kpis['oos_lock']['sha256'][:12]}... | "
        f"dominance violations={kpis['dominance_audit']['daily_dominance_violations']} | "
        f"data/processed={sb['data_processed_total_bytes']:,} bytes ({sb['data_processed_total_mb']:.3f} MB)"
    )
    for row in kpis["h1_h4_verdicts"]:
        print(f"  [{row['verdict']}] {row['hypothesis_id']}: {row['summary']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
