"""TDD zero-leakage, forecast metric, DM test, OOS lock, and 2025 artifact tests."""

from __future__ import annotations

import copy
import hashlib
import json
import re

import numpy as np
import pandas as pd
import pytest

from de_bess.config import (
    REPO_ROOT,
    compute_oos_lock_hash,
    load_config,
    oos_lock_payload,
    verify_oos_lock,
)
from de_bess.models.arena import run_forecasting_arena
from de_bess.models.ensemble import (
    EXPERT_MODELS,
    MODEL_NAMES,
    compute_confidence_score,
    compute_dm_matrix,
    compute_forecast_metrics,
    compute_online_ewa_weights,
    compute_residual_uncertainty,
    compute_smape,
    generate_day_scenarios,
    multivariate_dm_test,
    predict_weekly_naive,
)
from de_bess.models.lear import LEAR_MODEL_SPECS, forecast_lear_rolling
from de_bess.models.lgbm_mlf import forecast_lgbm_rolling


def _make_synthetic_panel(n_days: int = 120, start: str = "2024-01-01", seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=n_days * 24, freq="h")
    hours = ts.hour.to_numpy()
    t = np.arange(len(ts), dtype=np.float64)
    load = 52000.0 + 9000.0 * np.sin(2.0 * np.pi * (hours - 7) / 24.0) + rng.normal(0.0, 900.0, len(ts))
    solar = np.maximum(0.0, np.sin(2.0 * np.pi * (hours - 6) / 24.0)) * (
        10000.0 + 6000.0 * np.sin(2.0 * np.pi * t / (24.0 * 30.0))
    )
    wind_on = np.maximum(0.0, 12000.0 + 5000.0 * np.cos(2.0 * np.pi * t / 72.0) + rng.normal(0.0, 700.0, len(ts)))
    wind_off = np.maximum(0.0, 2800.0 + 1100.0 * np.sin(2.0 * np.pi * t / 96.0) + rng.normal(0.0, 250.0, len(ts)))
    wind_total = wind_on + wind_off
    ren_total = solar + wind_total
    residual = load - ren_total
    ramp = np.diff(residual, prepend=residual[0])
    price = (
        65.0
        + 0.0022 * residual
        + 0.0005 * ramp
        + 12.0 * np.sin(2.0 * np.pi * ts.day_of_week.to_numpy() / 7.0)
        + rng.normal(0.0, 6.0, len(ts))
    )
    return pd.DataFrame(
        {
            "timestamp_de": ts,
            "date": ts.strftime("%Y-%m-%d"),
            "year": ts.year.astype(np.int64),
            "month": ts.month.astype(np.int64),
            "day_of_week": ts.day_of_week.astype(np.int64),
            "hour": hours.astype(np.int64),
            "dst_flag": "normal",
            "da_resolution": "60min",
            "short_gap_interp": False,
            "long_gap_flag": False,
            "gap_flag": "ok",
            "data_source": "synthetic",
            "price_da_eur_mwh": price,
            "load_forecast_mw": load,
            "solar_mw": solar,
            "wind_onshore_mw": wind_on,
            "wind_offshore_mw": wind_off,
            "wind_total_mw": wind_total,
            "ren_total_mw": ren_total,
            "residual_load_mw": residual,
            "residual_load_ramp_mw": ramp,
        }
    )


def _run_synthetic_arena_slice(
    panel: pd.DataFrame,
    eval_dates: pd.DatetimeIndex,
    offset_days: int = 25,
    lear_short_window: int = 35,
    lear_long_window: int = 70,
    lear_vanilla_window: int = 70,
) -> dict[str, object]:
    """Run all 7 models, EWA weights, quantiles, confidence score, and 20 scenarios causally."""
    # offset_days prior days (> 20 scenarios) ending strictly at eval_dates[-1]
    hist_dates = pd.date_range(eval_dates[0] - pd.Timedelta(days=offset_days), eval_dates[-1], freq="D")

    naive_df = predict_weekly_naive(panel, eval_dates)
    lear_preds: dict[str, pd.DataFrame] = {}
    windows = {
        "lear_vanilla": lear_vanilla_window,
        "lear_short": lear_short_window,
        "lear_long": lear_long_window,
    }
    for name, spec in LEAR_MODEL_SPECS.items():
        lear_preds[name] = forecast_lear_rolling(
            panel=panel,
            target_dates=hist_dates,
            model_name=name,
            calibration_window=windows[name],
            price_col="price_da_eur_mwh",
            exog_cols=list(spec["exog_cols"]),  # type: ignore[arg-type]
            criterion="aic",
            max_iter=1000,
            allow_expanding=True,
            max_workers=4,
        )

    lgbm_params = {
        "n_estimators": 40,
        "learning_rate": 0.08,
        "num_leaves": 15,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "random_state": 42,
    }
    lgbm_hist = forecast_lgbm_rolling(
        panel=panel,
        target_dates=hist_dates,
        lgbm_params=lgbm_params,
        retrain_days=7,
    )

    merged = panel[["timestamp_de", "date", "price_da_eur_mwh"]].merge(
        lear_preds["lear_vanilla"], on="timestamp_de", how="inner"
    )
    for name in ("lear_short", "lear_long"):
        merged = merged.merge(lear_preds[name], on="timestamp_de", how="inner")
    merged = merged.merge(lgbm_hist[["timestamp_de", "lgbm"]], on="timestamp_de", how="inner")
    merged = merged.merge(
        predict_weekly_naive(panel, pd.DatetimeIndex(merged["date"].unique())),
        on="timestamp_de",
        how="inner",
    )
    merged["ens_equal"] = merged[list(EXPERT_MODELS)].mean(axis=1)
    merged["expert_std"] = merged[list(EXPERT_MODELS)].std(axis=1, ddof=1)

    ewa_weights = compute_online_ewa_weights(
        merged,
        eval_dates=eval_dates,
        eta=0.1,
        window_days=30,
        shrinkage=0.15,
    )
    merged_eval = merged[merged["timestamp_de"].dt.normalize().isin(eval_dates)].copy()
    merged_eval = merged_eval.merge(ewa_weights[["date", "w_lear_short", "w_lear_long", "w_lgbm"]], on="date")
    merged_eval["ens_ewa"] = (
        merged_eval["w_lear_short"] * merged_eval["lear_short"]
        + merged_eval["w_lear_long"] * merged_eval["lear_long"]
        + merged_eval["w_lgbm"] * merged_eval["lgbm"]
    )

    # Full history ens_ewa (for <= D-1 residuals)
    all_dates = pd.DatetimeIndex(sorted(pd.to_datetime(merged["date"].unique())))
    ewa_all = compute_online_ewa_weights(merged, eval_dates=all_dates, eta=0.1, window_days=30, shrinkage=0.15)
    hist_with_ewa = merged.merge(ewa_all[["date", "w_lear_short", "w_lear_long", "w_lgbm"]], on="date")
    hist_with_ewa["ens_ewa"] = (
        hist_with_ewa["w_lear_short"] * hist_with_ewa["lear_short"]
        + hist_with_ewa["w_lear_long"] * hist_with_ewa["lear_long"]
        + hist_with_ewa["w_lgbm"] * hist_with_ewa["lgbm"]
    )

    unc_df, scenarios = compute_residual_uncertainty(
        hist_with_ewa,
        eval_dates=eval_dates,
        residual_window_days=60,
        n_scenarios=20,
        quantiles=(0.10, 0.50, 0.90),
        random_state=42,
    )
    merged_eval = merged_eval.merge(
        unc_df[["timestamp_de", "p10_eur_mwh", "p50_eur_mwh", "p90_eur_mwh", "confidence_score"]],
        on="timestamp_de",
    )
    return {
        "naive_eval": naive_df,
        "forecasts": merged_eval.sort_values("timestamp_de").reset_index(drop=True),
        "ewa_weights": ewa_weights.sort_values("date").reset_index(drop=True),
        "scenarios": scenarios,
    }


@pytest.mark.parametrize(
    ("target_str", "offset_days", "expected_naive_lag", "expect_lgbm_anchor"),
    [
        ("2024-04-20", 25, 7, False),  # Saturday (lag=7), non-anchor offset 25
        ("2024-04-23", 28, 1, True),   # Tuesday (lag=1), exact lgbm retrain anchor (28 % 7 == 0)
    ],
)
def test_zero_leakage_all_7_models_ewa_quantiles_and_scenarios(
    target_str: str,
    offset_days: int,
    expected_naive_lag: int,
    expect_lgbm_anchor: bool,
) -> None:
    """Mutating day D's realized price must change ALL outputs for day D by strictly 0.0."""
    panel = _make_synthetic_panel(n_days=120, start="2024-01-01", seed=11)
    target_day = pd.Timestamp(target_str)
    actual_lag = 7 if int(target_day.day_of_week) in (0, 5, 6) else 1
    assert actual_lag == expected_naive_lag
    assert (offset_days % 7 == 0) is expect_lgbm_anchor
    eval_dates = pd.DatetimeIndex([target_day])

    base = _run_synthetic_arena_slice(panel, eval_dates, offset_days=offset_days)

    mutated = panel.copy()
    mask_d = mutated["timestamp_de"].dt.normalize() == target_day
    assert int(mask_d.sum()) == 24
    mutated.loc[mask_d, "price_da_eur_mwh"] += 500.0

    pert = _run_synthetic_arena_slice(mutated, eval_dates, offset_days=offset_days)

    fc_base: pd.DataFrame = base["forecasts"]  # type: ignore[assignment]
    fc_pert: pd.DataFrame = pert["forecasts"]  # type: ignore[assignment]
    assert len(fc_base) == 24

    for col in (*MODEL_NAMES, "expert_std", "p10_eur_mwh", "p50_eur_mwh", "p90_eur_mwh", "confidence_score"):
        diff = np.max(np.abs(fc_base[col].to_numpy() - fc_pert[col].to_numpy()))
        assert diff == 0.0, f"Leakage detected in {col}: max |delta| = {diff}"

    ewa_base: pd.DataFrame = base["ewa_weights"]  # type: ignore[assignment]
    ewa_pert: pd.DataFrame = pert["ewa_weights"]  # type: ignore[assignment]
    for col in ("w_lear_short", "w_lear_long", "w_lgbm"):
        diff = np.max(np.abs(ewa_base[col].to_numpy() - ewa_pert[col].to_numpy()))
        assert diff == 0.0, f"Leakage detected in EWA weight {col}: max |delta| = {diff}"

    sc_base: dict[str, np.ndarray] = base["scenarios"]  # type: ignore[assignment]
    sc_pert: dict[str, np.ndarray] = pert["scenarios"]  # type: ignore[assignment]
    key = target_day.strftime("%Y-%m-%d")
    assert sc_base[key].shape == (20, 24)
    assert np.max(np.abs(sc_base[key] - sc_pert[key])) == 0.0


def test_run_forecasting_arena_wiring_and_zero_leakage() -> None:
    """Exercise run_forecasting_arena(..., save_outputs=False) directly with day-D mutation & warm-start guard."""
    panel = _make_synthetic_panel(n_days=97, start="2024-10-01", seed=23)  # through 2025-01-05
    cfg = copy.deepcopy(load_config())
    cfg["forecasting"]["lear_vanilla_days"] = 35
    cfg["forecasting"]["lear_short_days"] = 21
    cfg["forecasting"]["lear_long_days"] = 35
    cfg["forecasting"]["ewa_window_days"] = 15
    cfg["forecasting"]["residual_window_days"] = 25
    cfg["forecasting"]["lgbm_params"]["n_estimators"] = 20
    cfg["forecasting"]["lgbm_params"]["num_leaves"] = 15
    cfg["forecasting"]["lgbm_params"]["min_child_samples"] = 10
    cfg["oos_lock"]["status"] = "frozen_2024_oos"
    cfg["oos_lock"]["sha256"] = compute_oos_lock_hash(cfg)

    warm_slice = panel.loc[
        (panel["timestamp_de"] >= pd.Timestamp("2024-12-01"))
        & (panel["timestamp_de"] <= pd.Timestamp("2024-12-31 23:00:00")),
        ["timestamp_de", "date", "year", "month", "day_of_week", "hour", "price_da_eur_mwh"],
    ].copy()
    for i, col in enumerate(MODEL_NAMES):
        warm_slice[col] = warm_slice["price_da_eur_mwh"] + (i - 3) * 1.5
    warm_slice["expert_std"] = 3.0

    # Trailing warm-start gap must fail loudly
    gapped_warm = warm_slice.loc[warm_slice["date"] != "2024-12-30"].copy()
    with pytest.raises(ValueError, match="contiguous 24h trailing days"):
        run_forecasting_arena(
            panel,
            cfg,
            forecasts_2024_df=gapped_warm,
            max_workers=2,
            save_outputs=False,
            eval_dates=[pd.Timestamp("2025-01-01")],
        )

    # 2025-01-01 (Wed, lgbm retrain anchor) and 2025-01-02 (Thu, lag=1 for naive)
    eval_dates = [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-01-02")]
    base = run_forecasting_arena(
        panel, cfg, forecasts_2024_df=warm_slice, max_workers=2, save_outputs=False, eval_dates=eval_dates
    )
    mutated = panel.copy()
    mutated.loc[mutated["date"] == "2025-01-01", "price_da_eur_mwh"] += 500.0
    pert = run_forecasting_arena(
        mutated, cfg, forecasts_2024_df=warm_slice, max_workers=2, save_outputs=False, eval_dates=eval_dates
    )

    fc_b = base["forecasts_2025"].query("date == '2025-01-01'").reset_index(drop=True)
    fc_p = pert["forecasts_2025"].query("date == '2025-01-01'").reset_index(drop=True)
    for col in (*MODEL_NAMES, "expert_std", "p10_eur_mwh", "p50_eur_mwh", "p90_eur_mwh", "confidence_score"):
        assert np.max(np.abs(fc_b[col].to_numpy() - fc_p[col].to_numpy())) == 0.0

    ew_b = base["ewa_weights_2025"].query("date == '2025-01-01'").reset_index(drop=True)
    ew_p = pert["ewa_weights_2025"].query("date == '2025-01-01'").reset_index(drop=True)
    for col in ("w_lear_short", "w_lear_long", "w_lgbm"):
        assert np.max(np.abs(ew_b[col].to_numpy() - ew_p[col].to_numpy())) == 0.0

    assert base["scenarios_2025"]["2025-01-01"].shape == (20, 24)
    assert np.max(np.abs(base["scenarios_2025"]["2025-01-01"] - pert["scenarios_2025"]["2025-01-01"])) == 0.0

    # Non-vacuity: day D+1 (Thursday, lag=1) naive MUST reflect the +500 mutation on day D
    fc_b_next = base["forecasts_2025"].query("date == '2025-01-02'")["naive"].to_numpy()
    fc_p_next = pert["forecasts_2025"].query("date == '2025-01-02'")["naive"].to_numpy()
    np.testing.assert_allclose(fc_p_next - fc_b_next, 500.0, atol=1e-12)


def test_ensemble_input_guards() -> None:
    """Reject misordered quantiles, duplicate timestamps, and non-0..23 daily hour grids."""
    ts = pd.date_range("2025-01-01", periods=48, freq="h")
    df = pd.DataFrame(
        {
            "timestamp_de": ts,
            "price_da_eur_mwh": np.linspace(50.0, 97.0, 48),
            "lear_short": np.linspace(51.0, 98.0, 48),
            "lear_long": np.linspace(49.0, 96.0, 48),
            "lgbm": np.linspace(50.5, 97.5, 48),
            "ens_ewa": np.linspace(50.0, 97.0, 48),
            "expert_std": np.full(48, 1.5),
        }
    )
    eval_day = [pd.Timestamp("2025-01-02")]

    with pytest.raises(ValueError, match="strictly ordered quantiles"):
        compute_residual_uncertainty(df, eval_dates=eval_day, quantiles=(0.90, 0.50, 0.10))

    dup_df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate timestamps"):
        compute_online_ewa_weights(dup_df, eval_dates=eval_day)
    with pytest.raises(ValueError, match="duplicate timestamps"):
        compute_residual_uncertainty(dup_df, eval_dates=eval_day)

    # Shifted hour (starts at 01:00 and wraps 00:00 of next day -> 24 rows for day 1 missing hour 0)
    bad_hr_df = df.copy()
    bad_hr_df.loc[bad_hr_df.index == 0, "timestamp_de"] = pd.Timestamp("2025-01-01 23:30:00")
    with pytest.raises(ValueError, match="0\\.\\.23"):
        compute_online_ewa_weights(bad_hr_df, eval_dates=eval_day)
    with pytest.raises(ValueError, match="0\\.\\.23"):
        compute_residual_uncertainty(bad_hr_df, eval_dates=eval_day)


def test_weekly_naive_rule_exact_efp_lags() -> None:
    panel = _make_synthetic_panel(n_days=21, start="2025-01-06", seed=3)  # Monday start
    # Evaluate full week 2025-01-13 (Mon) .. 2025-01-19 (Sun)
    eval_dates = pd.date_range("2025-01-13", "2025-01-19", freq="D")
    pred = predict_weekly_naive(panel, eval_dates).set_index("timestamp_de")["naive"]
    actual = panel.set_index("timestamp_de")["price_da_eur_mwh"]

    for d in eval_dates:
        lag_days = 7 if d.day_of_week in (0, 5, 6) else 1
        hrs = pd.date_range(d, periods=24, freq="h")
        expected = actual.loc[hrs - pd.Timedelta(days=lag_days)].to_numpy()
        np.testing.assert_array_equal(pred.loc[hrs].to_numpy(), expected)


def test_generate_day_scenarios_preserves_correlation_and_determinism() -> None:
    rng = np.random.default_rng(99)
    base_vec = np.linspace(-10.0, 10.0, 24)
    scales = rng.uniform(0.5, 2.0, size=(60, 1))
    residuals = scales * base_vec[None, :]
    point = np.full(24, 80.0)

    s1 = generate_day_scenarios(point, residuals, "2025-07-04", n_scenarios=20, random_state=42)
    s2 = generate_day_scenarios(point, residuals, "2025-07-04", n_scenarios=20, random_state=42)
    assert s1.shape == (20, 24)
    np.testing.assert_array_equal(s1, s2)
    # Every scenario must equal point + an exact historical residual row (IEEE-754 round-trip tol)
    for row in s1:
        resid = row - point
        dists = np.max(np.abs(residuals - resid[None, :]), axis=1)
        assert float(np.min(dists)) <= 1e-12

    # Confidence score monotonic in uncertainty and bounded in [0, 100]
    hi = compute_confidence_score(10.0, 2.0)
    lo = compute_confidence_score(120.0, 40.0)
    assert 0.0 <= lo < hi <= 100.0
    assert compute_confidence_score(0.0, 0.0) == 100.0


def test_multivariate_dm_math_and_metrics() -> None:
    rng = np.random.default_rng(123)
    y_true = rng.normal(80.0, 25.0, size=(100, 24))
    pred_bad = y_true + rng.normal(0.0, 15.0, size=(100, 24))
    pred_good = y_true + rng.normal(0.0, 5.0, size=(100, 24))

    # Identical forecasts -> stat = 0, p = 1
    stat_eq, p_eq = multivariate_dm_test(y_true, pred_good, pred_good, norm=1)
    assert stat_eq == 0.0
    assert p_eq == 1.0

    # Manual norm=1 verification (H1: pred_good more accurate than pred_bad)
    d1 = np.mean(np.abs(y_true - pred_bad), axis=1) - np.mean(np.abs(y_true - pred_good), axis=1)
    expected_stat1 = float(np.mean(d1) / np.sqrt(np.var(d1, ddof=0) / d1.size))
    stat1, p1 = multivariate_dm_test(y_true, pred_bad, pred_good, norm=1)
    np.testing.assert_allclose(stat1, expected_stat1, rtol=1e-12, atol=1e-12)
    assert p1 < 1e-6

    # Reverse direction -> p close to 1
    stat_rev, p_rev = multivariate_dm_test(y_true, pred_good, pred_bad, norm=1)
    np.testing.assert_allclose(stat_rev, -expected_stat1, rtol=1e-12, atol=1e-12)
    assert p_rev > 1.0 - 1e-6

    # Manual norm=2 verification
    d2 = np.mean((y_true - pred_bad) ** 2, axis=1) - np.mean((y_true - pred_good) ** 2, axis=1)
    expected_stat2 = float(np.mean(d2) / np.sqrt(np.var(d2, ddof=0) / d2.size))
    stat2, p2 = multivariate_dm_test(y_true, pred_bad, pred_good, norm=2)
    np.testing.assert_allclose(stat2, expected_stat2, rtol=1e-12, atol=1e-12)
    assert p2 < 1e-6

    # DM matrix shape & diagonal
    fc_df = pd.DataFrame({"m1": pred_bad.ravel(), "m2": pred_good.ravel()})
    dm_df = compute_dm_matrix(y_true.ravel(), fc_df, norms=(1, 2))
    assert len(dm_df) == 8
    diag = dm_df[dm_df["model_row"] == dm_df["model_col"]]
    assert np.all(diag["p_value"] == 1.0)

    # Metrics + sMAPE negative-price caveat sanity
    metrics = compute_forecast_metrics(
        y_true=y_true.ravel(),
        y_pred=pred_good.ravel(),
        y_naive=pred_bad.ravel(),
    )
    assert metrics["rmae"] < 1.0
    assert metrics["mae"] > 0.0
    assert metrics["rmse"] >= metrics["mae"]
    assert metrics["spread_mae"] >= 0.0
    # Opposing signs give sMAPE = 200%
    assert compute_smape(np.array([-5.0]), np.array([5.0])) == pytest.approx(200.0)


def test_oos_lock_sha256_integrity() -> None:
    cfg = load_config()
    assert cfg["oos_lock"]["status"] == "frozen_2024_oos"
    digest = verify_oos_lock(cfg)
    assert len(digest) == 64
    assert digest == compute_oos_lock_hash(cfg)

    for mutate_fn in (
        lambda c: c["forecasting"]["lgbm_params"].update({"num_leaves": 99}),
        lambda c: c["forecasting"].update({"ewa_eta": 0.999}),
        lambda c: c["forecasting"].update({"ewa_shrinkage": 0.42}),
        lambda c: c["optimization"].update({"cvar_beta": 0.99}),
    ):
        tampered = copy.deepcopy(cfg)
        mutate_fn(tampered)
        with pytest.raises(ValueError, match="OOS lock"):
            verify_oos_lock(tampered)

    # Parse fenced JSON payload from docs/OOS_LOCK.md and verify canonical SHA-256 matches config.yaml
    lock_doc = (REPO_ROOT / cfg["oos_lock"]["lock_doc"]).read_text(encoding="utf-8")
    assert digest in lock_doc
    assert "frozen_2024_oos" in lock_doc
    json_match = re.search(r"```json\s*(\{.*?\})\s*```", lock_doc, flags=re.DOTALL)
    assert json_match is not None, "docs/OOS_LOCK.md must embed a fenced JSON payload block."
    doc_payload = json.loads(json_match.group(1))
    assert doc_payload == oos_lock_payload(cfg)
    doc_canonical = json.dumps(doc_payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert hashlib.sha256(doc_canonical.encode("utf-8")).hexdigest() == cfg["oos_lock"]["sha256"]

    # Lock doc must NOT contain 2025 out-of-sample metric tables, dates, or realized metrics
    for forbidden_marker in (
        "2025 Out-of-Sample",
        "2025-01-01",
        "2025-12-31",
        "11.4218",
        "0.4159",
        "28.1868",
        "3.9211",
        "12.4816",
        "0.4545",
    ):
        assert forbidden_marker not in lock_doc, f"2025 OOS marker leaked into OOS_LOCK.md: {forbidden_marker}"


def test_persisted_2025_artifacts_and_lear_long_beats_naive() -> None:
    fc_path = REPO_ROOT / "data" / "processed" / "forecasts_de.parquet"
    ewa_path = REPO_ROOT / "data" / "processed" / "ewa_weights_de.parquet"
    dm_path = REPO_ROOT / "data" / "processed" / "dm_matrix_de.parquet"
    assert fc_path.exists() and ewa_path.exists() and dm_path.exists()

    fc = pd.read_parquet(fc_path)
    ewa = pd.read_parquet(ewa_path)
    dm = pd.read_parquet(dm_path)

    assert len(fc) == 8760
    assert int(fc.isna().sum().sum()) == 0
    assert int(ewa.isna().sum().sum()) == 0
    assert int(dm.isna().sum().sum()) == 0
    assert list(fc["year"].unique()) == [2025]
    assert np.all(fc["p10_eur_mwh"] <= fc["p50_eur_mwh"] + 1e-12)
    assert np.all(fc["p50_eur_mwh"] <= fc["p90_eur_mwh"] + 1e-12)
    assert np.all((fc["confidence_score"] >= 0.0) & (fc["confidence_score"] <= 100.0))

    assert len(ewa) == 365
    w_sum = ewa[["w_lear_short", "w_lear_long", "w_lgbm"]].sum(axis=1)
    np.testing.assert_allclose(w_sum.to_numpy(), 1.0, atol=1e-12)
    # shrinkage=0.15 -> lower bound 0.15/3 = 0.05, upper bound 0.85 + 0.05 = 0.90
    for col in ("w_lear_short", "w_lear_long", "w_lgbm"):
        assert float(ewa[col].min()) >= 0.05 - 1e-12
        assert float(ewa[col].max()) <= 0.90 + 1e-12

    assert len(dm) == 7 * 7 * 2
    assert np.all((dm["p_value"] >= 0.0) & (dm["p_value"] <= 1.0))

    metrics_long = compute_forecast_metrics(
        y_true=fc["price_da_eur_mwh"].to_numpy(),
        y_pred=fc["lear_long"].to_numpy(),
        y_naive=fc["naive"].to_numpy(),
    )
    assert metrics_long["rmae"] < 1.0, f"Expected lear_long rMAE < 1.0, got {metrics_long['rmae']:.4f}"

    # Compact data/processed budget check (< 10 MB total)
    total_bytes = sum(p.stat().st_size for p in (REPO_ROOT / "data" / "processed").glob("*") if p.is_file())
    assert total_bytes < 10 * 1024 * 1024, f"data/processed exceeds 10 MB: {total_bytes}"
