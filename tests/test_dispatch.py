"""Stage 3 hard-gate tests for Pyomo+HiGHS deterministic, CVaR80 stochastic & 15m MILP."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from de_bess.optimization.milp import (
    DailyDispatchResult,
    DeterministicBESSSolver,
    StochasticCVaRSolver,
    compute_rule_quantile_dispatch,
    evaluate_dispatch_on_prices,
    run_rolling_strategy,
)


def test_constant_price_zero_action_ideal_and_realistic() -> None:
    prices = np.full(24, 50.0, dtype=np.float64)
    for rte, c_deg, tb in ((0.90, 0.0, 1e-4), (0.85, 20.0, 0.0), (1.0, 0.0, 1e-4)):
        solver = DeterministicBESSSolver(power_mw=1.0, energy_mwh=2.0, n_steps=24, dt_hours=1.0)
        # Consistent rolling terminal value v_end = 50.0 -> zero incentive to charge or discharge
        res_roll = solver.solve(
            forecast_prices=prices,
            soc_init=0.5,
            v_end=50.0,
            rte=rte,
            c_deg_eur_mwh=c_deg,
            max_daily_cycles=1.5,
            tie_breaker_eur_mwh=tb,
            daily_reset=False,
        )
        assert res_roll.termination == "optimal"
        assert np.allclose(res_roll.p_ch_mw, 0.0, atol=1e-9)
        assert np.allclose(res_roll.p_dis_mw, 0.0, atol=1e-9)
        assert np.allclose(res_roll.soc_profile, 0.5, atol=1e-9)

        # daily_reset enforces soc[T] == soc[0] == 0.5 -> strictly zero action even with v_end = 0.0
        res_reset = solver.solve(
            forecast_prices=prices,
            soc_init=0.5,
            v_end=0.0,
            rte=rte,
            c_deg_eur_mwh=c_deg,
            max_daily_cycles=1.5,
            tie_breaker_eur_mwh=tb,
            daily_reset=True,
        )
        assert res_reset.termination == "optimal"
        assert np.allclose(res_reset.p_ch_mw, 0.0, atol=1e-9)
        assert np.allclose(res_reset.p_dis_mw, 0.0, atol=1e-9)
        assert np.allclose(res_reset.soc_profile, 0.5, atol=1e-9)


def test_two_price_analytical_profit_exact() -> None:
    prices = np.array([20.0, 120.0], dtype=np.float64)
    solver = DeterministicBESSSolver(power_mw=1.0, energy_mwh=2.0, n_steps=2, dt_hours=1.0)

    # Ideal: RTE=0.90, c_deg=0.0, soc_init=0.0, v_end=0.0 -> 120*0.90 - 20 = 88.0 EUR
    res_ideal = solver.solve(
        forecast_prices=prices,
        soc_init=0.0,
        v_end=0.0,
        rte=0.90,
        c_deg_eur_mwh=0.0,
        max_daily_cycles=1.5,
        tie_breaker_eur_mwh=1e-4,
        daily_reset=False,
    )
    assert res_ideal.termination == "optimal"
    settled_ideal = evaluate_dispatch_on_prices(
        p_ch_mw=res_ideal.p_ch_mw,
        p_dis_mw=res_ideal.p_dis_mw,
        realized_prices=prices,
        dt_hours=1.0,
        c_deg_eur_mwh=0.0,
        energy_mwh=2.0,
    )
    assert abs(settled_ideal["net_profit_eur"] - 88.0) < 1e-4

    # Realistic: RTE=0.85, c_deg=20.0 -> 120*0.85 - 20 - 20*0.85 = 65.0 EUR
    res_real = solver.solve(
        forecast_prices=prices,
        soc_init=0.0,
        v_end=0.0,
        rte=0.85,
        c_deg_eur_mwh=20.0,
        max_daily_cycles=1.5,
        tie_breaker_eur_mwh=0.0,
        daily_reset=False,
    )
    assert res_real.termination == "optimal"
    settled_real = evaluate_dispatch_on_prices(
        p_ch_mw=res_real.p_ch_mw,
        p_dis_mw=res_real.p_dis_mw,
        realized_prices=prices,
        dt_hours=1.0,
        c_deg_eur_mwh=20.0,
        energy_mwh=2.0,
    )
    assert abs(settled_real["net_profit_eur"] - 65.0) < 1e-4

    # daily_reset from soc_init=0.5 -> still charges 1.0 MWh at 20, discharges 0.90 MWh at 120 -> 88.0 EUR
    res_reset = solver.solve(
        forecast_prices=prices,
        soc_init=0.5,
        v_end=0.0,
        rte=0.90,
        c_deg_eur_mwh=0.0,
        max_daily_cycles=1.5,
        tie_breaker_eur_mwh=1e-4,
        daily_reset=True,
    )
    assert res_reset.termination == "optimal"
    assert abs(res_reset.soc_profile[-1] - 0.5) < 1e-7
    settled_reset = evaluate_dispatch_on_prices(
        p_ch_mw=res_reset.p_ch_mw,
        p_dis_mw=res_reset.p_dis_mw,
        realized_prices=prices,
        dt_hours=1.0,
        c_deg_eur_mwh=0.0,
        energy_mwh=2.0,
    )
    assert abs(settled_reset["net_profit_eur"] - 88.0) < 1e-4


def test_negative_150_no_simultaneous_charge_discharge() -> None:
    prices = np.full(24, -150.0, dtype=np.float64)
    solver = DeterministicBESSSolver(power_mw=1.0, energy_mwh=2.0, n_steps=24, dt_hours=1.0)
    for rte, c_deg, tb in ((0.90, 0.0, 1e-4), (0.85, 20.0, 0.0)):
        res = solver.solve(
            forecast_prices=prices,
            soc_init=0.5,
            v_end=-150.0,
            rte=rte,
            c_deg_eur_mwh=c_deg,
            max_daily_cycles=1.5,
            tie_breaker_eur_mwh=tb,
            daily_reset=False,
        )
        assert res.termination == "optimal"
        # Binary exclusivity must hold strictly at every step even under deep negative prices
        assert np.all(res.p_ch_mw * res.p_dis_mw <= 1e-9)
        assert np.all(res.soc_profile >= -1e-9)
        assert np.all(res.soc_profile <= 1.0 + 1e-9)
        efc = float(np.sum(res.p_dis_mw) / 2.0)
        assert efc <= 1.5 + 1e-6


def test_soc_bounds_and_cycle_cap_on_volatile_prices() -> None:
    prices = np.array(
        [10, -80, -250, 20, 150, 400, -100, 350, -50, 500, 0, -200,
         50, 300, -120, 450, 600, -90, 10, 250, -30, 180, 20, 40],
        dtype=np.float64,
    )
    solver = DeterministicBESSSolver(power_mw=1.0, energy_mwh=2.0, n_steps=24, dt_hours=1.0)
    for cap in (1.0, 1.5, 2.0):
        res = solver.solve(
            forecast_prices=prices,
            soc_init=0.5,
            v_end=80.0,
            rte=0.85,
            c_deg_eur_mwh=20.0,
            max_daily_cycles=cap,
            tie_breaker_eur_mwh=0.0,
            daily_reset=False,
        )
        assert res.termination == "optimal"
        assert np.all(res.p_ch_mw * res.p_dis_mw <= 1e-9)
        assert np.all(res.p_ch_mw >= -1e-9) and np.all(res.p_ch_mw <= 1.0 + 1e-9)
        assert np.all(res.p_dis_mw >= -1e-9) and np.all(res.p_dis_mw <= 1.0 + 1e-9)
        assert np.all(res.soc_profile >= -1e-9) and np.all(res.soc_profile <= 1.0 + 1e-9)
        efc = float(np.sum(res.p_dis_mw) / 2.0)
        assert efc <= cap + 1e-6


def test_rolling_carryover_and_terminal_value_vs_daily_reset() -> None:
    day1 = np.full(24, 10.0, dtype=np.float64)
    day2 = np.full(24, 150.0, dtype=np.float64)
    realized = np.vstack([day1, day2])
    dates = ["2025-01-01", "2025-01-02"]
    v_ends = np.array([100.0, 100.0], dtype=np.float64)

    res_roll = run_rolling_strategy(
        dates=dates,
        realized_prices=realized,
        forecast_prices=realized,
        v_end_values=v_ends,
        rte=0.85,
        c_deg_eur_mwh=20.0,
        max_daily_cycles=1.5,
        tie_breaker_eur_mwh=0.0,
        soc_init=0.5,
        daily_reset=False,
    )
    assert res_roll["daily"].loc[0, "soc_end"] > 0.99
    assert abs(res_roll["daily"].loc[1, "soc_init"] - res_roll["daily"].loc[0, "soc_end"]) < 1e-9

    res_reset = run_rolling_strategy(
        dates=dates,
        realized_prices=realized,
        forecast_prices=realized,
        v_end_values=v_ends,
        rte=0.85,
        c_deg_eur_mwh=20.0,
        max_daily_cycles=1.5,
        tie_breaker_eur_mwh=0.0,
        soc_init=0.5,
        daily_reset=True,
    )
    assert np.allclose(res_reset["daily"]["soc_end"], 0.5, atol=1e-7)
    assert res_roll["daily"]["net_profit_eur"].sum() > res_reset["daily"]["net_profit_eur"].sum()


def test_stochastic_cvar_matches_deterministic_on_identical_scenarios() -> None:
    prices = np.linspace(10.0, 180.0, 24, dtype=np.float64)
    prices[10:14] = -20.0
    scenarios = np.tile(prices, (20, 1))

    det = DeterministicBESSSolver(power_mw=1.0, energy_mwh=2.0, n_steps=24, dt_hours=1.0)
    stoch = StochasticCVaRSolver(
        power_mw=1.0, energy_mwh=2.0, n_steps=24, n_scenarios=20, dt_hours=1.0, alpha=0.80, beta=0.50
    )

    r_det = det.solve(prices, soc_init=0.5, v_end=80.0, rte=0.85, c_deg_eur_mwh=20.0, max_daily_cycles=1.5)
    r_st = stoch.solve(scenarios, soc_init=0.5, v_end=80.0, rte=0.85, c_deg_eur_mwh=20.0, max_daily_cycles=1.5)

    assert r_st.termination == "optimal"
    # Objective value equals (1 + beta) * R_det (up to constant -v_end * E_nom * soc_init shift)
    det_val = evaluate_dispatch_on_prices(
        r_det.p_ch_mw, r_det.p_dis_mw, prices, dt_hours=1.0, c_deg_eur_mwh=20.0, energy_mwh=2.0
    )["net_profit_eur"] + 80.0 * 2.0 * (r_det.soc_profile[-1] - 0.5)
    st_val = evaluate_dispatch_on_prices(
        r_st.p_ch_mw, r_st.p_dis_mw, prices, dt_hours=1.0, c_deg_eur_mwh=20.0, energy_mwh=2.0
    )["net_profit_eur"] + 80.0 * 2.0 * (r_st.soc_profile[-1] - 0.5)
    assert abs(st_val - det_val) < 1e-4
    assert abs(r_st.objective_value - 1.5 * det_val) < 1e-3


def test_stochastic_cvar_cuts_cycling_on_noisy_thin_spread() -> None:
    # Mean spread = 60 -> 100 EUR/MWh barely beats RTE=0.85 + c_deg=20 friction (100*0.85 - 60 - 17 = +8 EUR/MWh)
    # Four worst scenarios invert sharply, making CVaR80 strongly discourage cycling.
    base = np.full(24, 80.0, dtype=np.float64)
    scenarios = np.tile(base, (20, 1))
    # 16 mildly favorable scenarios: charge hour 2 @ 55, discharge hour 18 @ 105 -> E_spread=+50
    for s in range(16):
        scenarios[s, 2] = 55.0
        scenarios[s, 18] = 105.0
    # 4 adverse inverted tail scenarios: hour 2 @ 80, hour 18 @ 20 (strong downside)
    for s in range(16, 20):
        scenarios[s, 2] = 80.0
        scenarios[s, 18] = 20.0

    # Mean scenario: hour 2 = 60.0, hour 18 = 88.0 -> profit = 88*0.85 - 60 - 20*0.85 = -2.2? Make favorable bigger!
    for s in range(16):
        scenarios[s, 2] = 45.0
        scenarios[s, 18] = 125.0
    # Check mean: hour 2 = (16*45 + 4*80)/20 = 52.0; hour 18 = (16*125 + 4*20)/20 = 104.0
    # Deterministic profit per 1 MW charge = 104*0.85 - 52 - 17 = +19.4 EUR -> det cycles!
    # Tail 4 scenarios profit per 1 MW charge = 20*0.85 - 80 - 17 = -80.0 EUR
    # CVaR obj per 1 MW charge = 19.4 + 0.50 * (-80.0) = -20.6 < 0 -> stoch holds idle!
    mean_forecast = scenarios.mean(axis=0)

    det = DeterministicBESSSolver(power_mw=1.0, energy_mwh=2.0, n_steps=24, dt_hours=1.0)
    stoch = StochasticCVaRSolver(
        power_mw=1.0, energy_mwh=2.0, n_steps=24, n_scenarios=20, dt_hours=1.0, alpha=0.80, beta=0.50
    )

    r_det = det.solve(
        mean_forecast, soc_init=0.5, v_end=0.0, rte=0.85, c_deg_eur_mwh=20.0, max_daily_cycles=1.5, daily_reset=True
    )
    r_st = stoch.solve(
        scenarios, soc_init=0.5, v_end=0.0, rte=0.85, c_deg_eur_mwh=20.0, max_daily_cycles=1.5, daily_reset=True
    )

    efc_det = float(np.sum(r_det.p_dis_mw) / 2.0)
    efc_st = float(np.sum(r_st.p_dis_mw) / 2.0)
    assert efc_det > 0.2
    assert efc_st < efc_det
    assert efc_st == pytest.approx(0.0, abs=1e-6)


def test_rule_quantile_zero_leakage_and_constraints() -> None:
    rng = np.random.default_rng(7)
    prior_7d = rng.uniform(20.0, 120.0, size=7 * 24)
    signal = np.linspace(10.0, 130.0, 24)
    res_a = compute_rule_quantile_dispatch(
        signal_prices=signal,
        prior_7d_prices=prior_7d,
        soc_init=0.5,
        rte=0.85,
        max_daily_cycles=1.5,
        q_low=0.20,
        q_high=0.80,
    )
    assert np.all(res_a.p_ch_mw * res_a.p_dis_mw <= 1e-9)
    assert np.all(res_a.soc_profile >= -1e-9) and np.all(res_a.soc_profile <= 1.0 + 1e-9)
    assert float(np.sum(res_a.p_dis_mw) / 2.0) <= 1.5 + 1e-6
    assert float(np.sum(res_a.p_dis_mw)) > 0.0
    # Strictly ignores day-D realized prices (function does not accept them)
    assert isinstance(res_a, DailyDispatchResult)

    # daily_reset mode must return soc_end == soc_init while obeying exclusivity & cycle cap
    res_reset = compute_rule_quantile_dispatch(
        signal_prices=signal,
        prior_7d_prices=prior_7d,
        soc_init=0.5,
        rte=0.85,
        max_daily_cycles=1.5,
        q_low=0.20,
        q_high=0.80,
        daily_reset=True,
    )
    assert np.all(res_reset.p_ch_mw * res_reset.p_dis_mw <= 1e-9)
    assert np.all(res_reset.soc_profile >= -1e-9) and np.all(res_reset.soc_profile <= 1.0 + 1e-9)
    assert abs(res_reset.soc_profile[-1] - 0.5) < 1e-7
    assert float(np.sum(res_reset.p_dis_mw) / 2.0) <= 1.5 + 1e-6


def test_15m_mtu_96_and_100_step_dst_solver() -> None:
    # 96-step day with strong within-hour spike
    hourly_base = np.full(24, 80.0, dtype=np.float64)
    p15_96 = np.repeat(hourly_base, 4)
    p15_96[40] = -20.0
    p15_96[41] = 180.0
    p15_96[42] = 80.0
    p15_96[43] = 80.0
    p60_24 = p15_96.reshape(24, 4).mean(axis=1)

    s15 = DeterministicBESSSolver(power_mw=1.0, energy_mwh=2.0, n_steps=96, dt_hours=0.25)
    s60 = DeterministicBESSSolver(power_mw=1.0, energy_mwh=2.0, n_steps=24, dt_hours=1.0)
    r15 = s15.solve(p15_96, soc_init=0.5, v_end=80.0, rte=0.85, c_deg_eur_mwh=20.0, max_daily_cycles=1.5)
    r60 = s60.solve(p60_24, soc_init=0.5, v_end=80.0, rte=0.85, c_deg_eur_mwh=20.0, max_daily_cycles=1.5)
    assert r15.termination == "optimal"
    assert r60.termination == "optimal"
    assert np.all(r15.p_ch_mw * r15.p_dis_mw <= 1e-9)
    assert float(np.sum(r15.p_dis_mw) * 0.25 / 2.0) <= 1.5 + 1e-6

    val_15 = evaluate_dispatch_on_prices(
        r15.p_ch_mw, r15.p_dis_mw, p15_96, dt_hours=0.25, c_deg_eur_mwh=20.0, energy_mwh=2.0
    )["net_profit_eur"] + 80.0 * 2.0 * (r15.soc_profile[-1] - 0.5)
    val_60 = evaluate_dispatch_on_prices(
        r60.p_ch_mw, r60.p_dis_mw, p60_24, dt_hours=1.0, c_deg_eur_mwh=20.0, energy_mwh=2.0
    )["net_profit_eur"] + 80.0 * 2.0 * (r60.soc_profile[-1] - 0.5)
    assert val_15 > val_60

    # 100-step DST fall-back day (25h)
    p15_100 = np.concatenate([p15_96, np.array([10.0, 200.0, 10.0, 200.0])])
    s100 = DeterministicBESSSolver(power_mw=1.0, energy_mwh=2.0, n_steps=100, dt_hours=0.25)
    r100 = s100.solve(p15_100, soc_init=0.5, v_end=80.0, rte=0.90, c_deg_eur_mwh=0.0, max_daily_cycles=1.5)
    assert r100.termination == "optimal"
    assert len(r100.p_ch_mw) == 100
    assert len(r100.soc_profile) == 101
    assert np.all(r100.p_ch_mw * r100.p_dis_mw <= 1e-9)
    assert float(np.sum(r100.p_dis_mw) * 0.25 / 2.0) <= 1.5 + 1e-6


def test_matched_soc_dominance_zero_violations() -> None:
    rng = np.random.default_rng(123)
    realized = rng.uniform(10.0, 150.0, size=(5, 24))
    noisy_fc = realized + rng.normal(0.0, 25.0, size=(5, 24))
    dates = pd.date_range("2025-05-01", periods=5).strftime("%Y-%m-%d").tolist()
    v_ends = np.full(5, 75.0, dtype=np.float64)

    res = run_rolling_strategy(
        dates=dates,
        realized_prices=realized,
        forecast_prices=noisy_fc,
        v_end_values=v_ends,
        rte=0.85,
        c_deg_eur_mwh=20.0,
        max_daily_cycles=1.5,
        tie_breaker_eur_mwh=0.0,
        soc_init=0.5,
        daily_reset=False,
    )
    assert int(res["daily"]["dominance_violation"].sum()) == 0
    assert (res["daily"]["dominance_gap_eur"] >= -1e-4).all()
