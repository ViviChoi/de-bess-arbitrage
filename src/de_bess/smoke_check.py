"""Task 1 toolchain verification, Zenodo LEAR benchmark, and 2-day ENTSO-E DE_LU probe."""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
import warnings
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus, urljoin, urlparse

import numpy as np
import pandas as pd
import pyomo.environ as pyo
import requests
from dotenv import load_dotenv
from entsoe import EntsoePandasClient
from lightgbm import LGBMRegressor
from mlforecast import MLForecast
from pyomo.contrib.appsi.solvers import Highs as AppsiHighs

from de_bess.config import load_config, resolve_within_repo
from de_bess.models.lear import LEARModel

_TOKEN_QUERY_RE = re.compile(
    r"(securityToken(?:=|%3D))(?:(?!%26)[^&\s'\"])+",
    re.IGNORECASE,
)


def _redact_secret(text: str, secret: str | None = None) -> str:
    cleaned = _TOKEN_QUERY_RE.sub(r"\1[REDACTED]", text)
    if secret:
        for variant in (secret, quote(secret, safe=""), quote_plus(secret)):
            if variant:
                cleaned = cleaned.replace(variant, "[REDACTED]")
    return cleaned


def run_milp_smoke(cfg: dict[str, Any]) -> dict[str, Any]:
    """Solve a 2-step analytical battery arbitrage MILP via Pyomo + appsi_highs."""
    model = pyo.ConcreteModel()
    model.T = pyo.RangeSet(0, 1)
    prices = {0: 20.0, 1: 120.0}
    p_max = 1.0
    e_max = 2.0
    eta = 0.90

    model.p_ch = pyo.Var(model.T, bounds=(0.0, p_max))
    model.p_dis = pyo.Var(model.T, bounds=(0.0, p_max))
    model.u = pyo.Var(model.T, domain=pyo.Binary)
    model.soc = pyo.Var(model.T, bounds=(0.0, 1.0))

    model.ch_lim = pyo.Constraint(model.T, rule=lambda m, t: m.p_ch[t] <= p_max * m.u[t])
    model.dis_lim = pyo.Constraint(model.T, rule=lambda m, t: m.p_dis[t] <= p_max * (1 - m.u[t]))

    def soc_balance(m: pyo.ConcreteModel, t: int) -> Any:
        prev = 0.0 if t == 0 else m.soc[t - 1]
        return m.soc[t] == prev + (eta * m.p_ch[t] - m.p_dis[t]) / e_max

    model.soc_bal = pyo.Constraint(model.T, rule=soc_balance)
    model.obj = pyo.Objective(
        expr=sum(prices[t] * (model.p_dis[t] - model.p_ch[t]) for t in model.T),
        sense=pyo.maximize,
    )

    solver_name = cfg["optimization"]["solver"]
    if solver_name == "appsi_highs":
        solver = AppsiHighs()
        res = solver.solve(model)
        term = str(res.termination_condition).lower()
    else:
        solver = pyo.SolverFactory(solver_name)
        res = solver.solve(model)
        term = str(res.solver.termination_condition).lower()

    profit = float(pyo.value(model.obj))
    analytical = prices[1] * eta * p_max - prices[0] * p_max  # 120*0.9 - 20 = 88.0 EUR
    err = abs(profit - analytical)
    if not (term == "optimal" or term.endswith(".optimal")) or err >= 1e-6:
        raise RuntimeError(f"MILP smoke failed: term={term}, profit={profit}, expected={analytical}")
    return {
        "solver": solver_name,
        "termination": term,
        "profit_eur": round(profit, 6),
        "analytical_eur": round(analytical, 6),
        "abs_error_eur": float(f"{err:.2e}"),
    }


def run_mlf_lgbm_smoke() -> dict[str, Any]:
    """Verify MLForecast + LightGBM end-to-end fit/predict (and macOS libomp)."""
    rng = np.random.default_rng(42)
    n_hours = 240
    ds = pd.date_range("2025-01-01", periods=n_hours, freq="h")
    solar = np.maximum(0.0, np.sin(2.0 * np.pi * (np.arange(n_hours) - 6) / 24.0)) * 10000.0
    y = 80.0 - 0.002 * solar + rng.normal(0.0, 2.0, size=n_hours)
    df = pd.DataFrame(
        {
            "unique_id": "DE_LU",
            "ds": ds,
            "y": y,
            "solar_mw": solar,
        }
    )
    future_ds = pd.date_range(ds[-1] + pd.Timedelta(hours=1), periods=24, freq="h")
    future_solar = np.maximum(0.0, np.sin(2.0 * np.pi * (np.arange(n_hours, n_hours + 24) - 6) / 24.0)) * 10000.0
    x_df = pd.DataFrame({"unique_id": "DE_LU", "ds": future_ds, "solar_mw": future_solar})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        mlf = MLForecast(
            models=[LGBMRegressor(n_estimators=20, num_leaves=15, random_state=42, verbosity=-1)],
            freq="h",
            lags=[24, 48],
        )
        mlf.fit(df, static_features=[])
        preds = mlf.predict(h=24, X_df=x_df)

    vals = preds["LGBMRegressor"].to_numpy(dtype=np.float64)
    if len(vals) != 24 or not np.all(np.isfinite(vals)):
        raise RuntimeError("MLForecast + LightGBM smoke returned invalid predictions.")
    return {
        "n_predictions": int(len(vals)),
        "pred_min": round(float(np.min(vals)), 3),
        "pred_max": round(float(np.max(vals)), 3),
        "all_finite": True,
    }


def _safe_https_download(
    url: str,
    dest: Path,
    allowed_hosts: set[str] | frozenset[str],
    timeout_s: int = 30,
    max_redirects: int = 3,
    max_bytes: int = 50_000_000,
) -> Path:
    """Download a public file over HTTPS with strict host/port/userinfo allowlisting and atomic write."""
    hosts = {h.lower() for h in allowed_hosts}
    current = url
    for _ in range(max_redirects + 1):
        parsed = urlparse(current)
        if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
            raise ValueError(f"Refusing URL containing userinfo: {parsed.hostname}")
        if parsed.port not in (None, 443):
            raise ValueError(f"Refusing disallowed URL port: {parsed.port}")
        if parsed.scheme != "https" or (parsed.hostname or "").lower() not in hosts:
            raise ValueError(f"Refusing disallowed URL scheme/host: {parsed.scheme}://{parsed.hostname}")

        with requests.get(current, timeout=timeout_s, allow_redirects=False, stream=True) as resp:
            if resp.status_code in {301, 302, 303, 307, 308}:
                location = resp.headers.get("Location")
                if not location:
                    raise RuntimeError("HTTP redirect missing Location header.")
                current = urljoin(current, location)
                continue
            resp.raise_for_status()

            content_length = resp.headers.get("Content-Length")
            if content_length is not None:
                try:
                    declared = int(content_length)
                except ValueError:
                    raise ValueError(f"Invalid Content-Length header: {content_length!r}") from None
                if declared > max_bytes:
                    raise ValueError(f"Download Content-Length {declared} exceeds max_bytes={max_bytes}")

            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp_path: Path | None = None
            total = 0
            try:
                with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False, suffix=".part") as tmp:
                    tmp_path = Path(tmp.name)
                    for chunk in resp.iter_content(chunk_size=65536):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > max_bytes:
                            raise ValueError(f"Download exceeded max_bytes={max_bytes}")
                        tmp.write(chunk)
                os.replace(tmp_path, dest)
                tmp_path = None
            finally:
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink()
            return dest
    raise RuntimeError(f"Exceeded max redirects ({max_redirects}) downloading {url}")


_ZENODO_ALLOWED_HOSTS = frozenset({"zenodo.org", "files.zenodo.org"})


def _load_zenodo_de(cfg: dict[str, Any]) -> tuple[pd.DataFrame, Path, bool]:
    raw_dir = resolve_within_repo(cfg["data"]["raw_dir"])
    cache_path = resolve_within_repo(raw_dir / "zenodo_DE.csv")
    cache_hit = cache_path.exists()
    if not cache_hit:
        _safe_https_download(
            url=cfg["data"]["zenodo_de_url"],
            dest=cache_path,
            allowed_hosts=_ZENODO_ALLOWED_HOSTS,
            timeout_s=int(cfg["data"]["http_timeout_seconds"]),
        )
    df = pd.read_csv(cache_path, index_col=0)
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    return df, cache_path, cache_hit


def run_lear_zenodo_smoke(cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify clean-room LEAR on public Lago et al. (2021) Zenodo DE.csv (28-day slice)."""
    df, cache_path, cache_hit = _load_zenodo_de(cfg)
    price_col = df.columns[0]
    exog_cols = list(df.columns[1:])
    cal_days = int(cfg["forecasting"]["zenodo_calibration_days"])
    test_days = int(cfg["forecasting"]["zenodo_smoke_test_days"])
    max_iter = int(cfg["forecasting"]["lear_max_iter"])
    criterion = str(cfg["forecasting"]["lear_ic_criterion"])

    # Lago et al. (2021) standard 2-year DE test window begins 2016-01-01 (731d to 2017-12-31)
    all_days = pd.DatetimeIndex(df.index.normalize().unique())
    test_start = pd.Timestamp("2016-01-01")
    if test_start not in all_days:
        test_start = all_days[-test_days]
    start_pos = int(all_days.get_loc(test_start))
    eval_days = all_days[start_pos : start_pos + test_days]

    model = LEARModel(calibration_window=cal_days, criterion=criterion, max_iter=max_iter)
    preds: list[np.ndarray] = []
    actuals: list[np.ndarray] = []
    for day in eval_days:
        pred_24 = model.forecast_next_day(df, next_day=day, price_col=price_col, exog_cols=exog_cols)
        day_end = day + pd.Timedelta(hours=23)
        actual_24 = df.loc[day:day_end, price_col].to_numpy(dtype=np.float64)
        preds.append(pred_24)
        actuals.append(actual_24)

    pred_arr = np.vstack(preds)
    act_arr = np.vstack(actuals)
    mae = float(np.mean(np.abs(act_arr - pred_arr)))
    rmse = float(np.sqrt(np.mean((act_arr - pred_arr) ** 2)))

    # Standard weekly naive benchmark (Tue-Fri D-1, Sat-Mon D-7) for context on same 28-day slice
    naive_preds: list[np.ndarray] = []
    for day in eval_days:
        lag = 1 if day.day_of_week in {1, 2, 3, 4} else 7
        ref = day - pd.Timedelta(days=lag)
        naive_preds.append(df.loc[ref : ref + pd.Timedelta(hours=23), price_col].to_numpy(dtype=np.float64))
    naive_mae = float(np.mean(np.abs(act_arr - np.vstack(naive_preds))))
    rmae = mae / naive_mae if naive_mae > 0 else float("nan")

    return {
        "cache_path": str(cache_path.relative_to(resolve_within_repo("."))),
        "cache_hit": cache_hit,
        "dataset_rows": int(len(df)),
        "dataset_columns": list(df.columns),
        "test_start": str(eval_days[0].date()),
        "test_end": str(eval_days[-1].date()),
        "n_test_days": int(len(eval_days)),
        "calibration_window_days": cal_days,
        "n_features": LEARModel.expected_n_features(len(exog_cols)),
        "mae_eur_mwh": round(mae, 4),
        "rmse_eur_mwh": round(rmse, 4),
        "naive_mae_eur_mwh": round(naive_mae, 4),
        "rmae_vs_naive": round(rmae, 4),
    }


def _summarize_index_resolution(index: pd.DatetimeIndex) -> str:
    if len(index) < 2:
        return "unknown"
    diffs = index.to_series().diff().dropna().value_counts()
    top = diffs.index[0]
    mins = int(top.total_seconds() // 60)
    return f"{mins}min"


def run_entsoe_probe(cfg: dict[str, Any]) -> dict[str, Any]:
    """Run live 2-day ENTSO-E DE_LU connectivity probe (post- & pre-SDAC 15-min cutover)."""
    env_path = resolve_within_repo(".env")
    load_dotenv(dotenv_path=env_path, override=False)
    raw_token = os.environ.get("ENTSOE_API_KEY")
    token = raw_token.strip() if raw_token else ""
    if not token:
        raise RuntimeError("ENTSOE_API_KEY is missing from environment / .env.")

    tz = str(cfg["project"]["timezone"])
    zone = str(cfg["project"]["bidding_zone"])
    timeout_s = int(cfg["data"]["http_timeout_seconds"])
    probe_cfg = cfg["data"]["probe_dates"]

    try:
        client = EntsoePandasClient(api_key=token, timeout=timeout_s)
    except Exception as exc:
        raise RuntimeError(_redact_secret(str(exc), token)) from None

    def _query_window(start_str: str, end_str: str) -> dict[str, Any]:
        start = pd.Timestamp(start_str, tz=tz)
        end = pd.Timestamp(end_str, tz=tz)
        da = client.query_day_ahead_prices(zone, start=start, end=end)
        # Drop inclusive right boundary timestamp if API returns end exactly
        da = da.loc[(da.index >= start) & (da.index < end)]
        if da.empty:
            raise RuntimeError(f"Empty DA price slice for {start_str}..{end_str}")

        load = client.query_load_forecast(zone, start=start, end=end)
        load = load.loc[(load.index >= start) & (load.index < end)]
        if load.empty:
            raise RuntimeError(f"Empty load forecast slice for {start_str}..{end_str}")

        ws = client.query_wind_and_solar_forecast(zone, start=start, end=end)
        ws = ws.loc[(ws.index >= start) & (ws.index < end)]
        if ws.empty:
            raise RuntimeError(f"Empty wind/solar forecast slice for {start_str}..{end_str}")

        expected_ws_cols = {"Solar", "Wind Onshore", "Wind Offshore"}
        missing_ws = sorted(expected_ws_cols - set(ws.columns))
        if missing_ws:
            raise RuntimeError(f"Missing expected wind/solar columns: {missing_ws}; got {list(ws.columns)}")

        return {
            "window": f"{start_str}..{end_str} ({tz})",
            "da_prices": {
                "rows": int(len(da)),
                "resolution": _summarize_index_resolution(da.index),
                "nan_count": int(da.isna().sum()),
                "min_eur_mwh": round(float(da.min()), 2),
                "max_eur_mwh": round(float(da.max()), 2),
                "mean_eur_mwh": round(float(da.mean()), 2),
            },
            "load_forecast": {
                "rows": int(len(load)),
                "columns": list(load.columns),
                "resolution": _summarize_index_resolution(load.index),
                "nan_count": int(load.isna().sum().sum()),
                "min_mw": round(float(load.iloc[:, 0].min()), 1),
                "max_mw": round(float(load.iloc[:, 0].max()), 1),
            },
            "wind_solar_forecast": {
                "rows": int(len(ws)),
                "columns": list(ws.columns),
                "resolution": _summarize_index_resolution(ws.index),
                "nan_count": int(ws.isna().sum().sum()),
                "solar_max_mw": round(float(ws["Solar"].max()), 1),
                "wind_onshore_max_mw": round(float(ws["Wind Onshore"].max()), 1),
                "wind_offshore_max_mw": round(float(ws["Wind Offshore"].max()), 1),
            },
        }

    try:
        post = _query_window(probe_cfg["post_cutover_start"], probe_cfg["post_cutover_end"])
        pre = _query_window(probe_cfg["pre_cutover_start"], probe_cfg["pre_cutover_end"])
    except Exception as exc:
        raise RuntimeError(f"ENTSO-E DE_LU probe failed: {_redact_secret(str(exc), token)}") from None

    return {
        "token_present": True,
        "zone": zone,
        "timezone": tz,
        "post_cutover": post,
        "pre_cutover": pre,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Task 1 toolchain smoke checks & ENTSO-E probe")
    parser.add_argument(
        "--mode",
        choices=("all", "milp", "mlf", "lear-zenodo", "entsoe-probe"),
        default="all",
    )
    parser.add_argument("--json-out", default=None, help="Optional repo-relative JSON output path")
    args = parser.parse_args(argv)

    cfg = load_config()
    results: dict[str, Any] = {}
    if args.mode in {"all", "milp"}:
        results["milp"] = run_milp_smoke(cfg)
    if args.mode in {"all", "mlf"}:
        results["mlf_lgbm"] = run_mlf_lgbm_smoke()
    if args.mode in {"all", "lear-zenodo"}:
        results["lear_zenodo"] = run_lear_zenodo_smoke(cfg)
    if args.mode in {"all", "entsoe-probe"}:
        results["entsoe_probe"] = run_entsoe_probe(cfg)

    rendered = json.dumps(results, indent=2)
    print(rendered)
    if args.json_out:
        out_path = resolve_within_repo(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
