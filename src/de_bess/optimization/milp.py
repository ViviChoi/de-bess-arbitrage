"""Reusable Pyomo + HiGHS MILP engine for German DE-LU BESS arbitrage.

Supports:
- Rolling-horizon deterministic MILP (ideal & realistic friction, binary exclusivity)
- ``daily_reset`` ablation (``soc[0] = soc[T] = soc_init``)
- 20-scenario first-stage locked Rockafellar-Uryasev CVaR80 stochastic MILP
- Native 15-minute MTU solver (``dt = 0.25h``, 96 steps or 100 steps on 25h DST fall-back)
- Strictly causal ``rule_quantile`` threshold baseline (``<= D-1`` 7-day P20/P80)
- Exact real-price settlement & matched-``soc_init`` daily dominance verification
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pyomo.environ as pyo
from pyomo.contrib.appsi.base import TerminationCondition as AppsiTerminationCondition
from pyomo.contrib.appsi.solvers import Highs as AppsiHighs

_EPS = 1e-9
_DOMINANCE_TOL_EUR = 1e-4


@dataclass(frozen=True)
class DailyDispatchResult:
    """Single-day physical dispatch schedule and solver status."""

    p_ch_mw: np.ndarray
    p_dis_mw: np.ndarray
    u_bin: np.ndarray
    soc_profile: np.ndarray
    objective_value: float
    termination: str


def evaluate_dispatch_on_prices(
    p_ch_mw: np.ndarray,
    p_dis_mw: np.ndarray,
    realized_prices: np.ndarray,
    dt_hours: float = 1.0,
    c_deg_eur_mwh: float = 20.0,
    energy_mwh: float = 2.0,
) -> dict[str, float]:
    """Settle a fixed physical schedule on realized prices (exact cash + wear accounting)."""
    p_ch = np.asarray(p_ch_mw, dtype=np.float64)
    p_dis = np.asarray(p_dis_mw, dtype=np.float64)
    prices = np.asarray(realized_prices, dtype=np.float64)
    if p_ch.shape != prices.shape or p_dis.shape != prices.shape:
        raise ValueError(
            f"Shape mismatch in settlement: p_ch={p_ch.shape}, p_dis={p_dis.shape}, prices={prices.shape}"
        )
    charge_mwh = float(np.sum(p_ch) * dt_hours)
    discharge_mwh = float(np.sum(p_dis) * dt_hours)
    gross_da_eur = float(np.sum(prices * (p_dis - p_ch) * dt_hours))
    wear_cost_eur = float(c_deg_eur_mwh * discharge_mwh)
    net_profit_eur = gross_da_eur - wear_cost_eur
    efc = discharge_mwh / float(energy_mwh)
    return {
        "charge_mwh": charge_mwh,
        "discharge_mwh": discharge_mwh,
        "gross_da_eur": gross_da_eur,
        "wear_cost_eur": wear_cost_eur,
        "net_profit_eur": net_profit_eur,
        "efc": efc,
    }


def _check_optimal_appsi(term: Any, context: str) -> str:
    if term != AppsiTerminationCondition.optimal:
        raise RuntimeError(f"HiGHS solver did not reach optimal status for {context}: {term}")
    return "optimal"


def _create_appsi_highs() -> AppsiHighs:
    solver = AppsiHighs()
    solver.config.stream_solver = False
    solver.config.load_solution = True
    # Keep mip_rel_gap very tight so analytical profit checks and dominance gaps stay exact
    solver.highs_options["mip_rel_gap"] = 1e-9
    solver.highs_options["mip_abs_gap"] = 1e-9
    solver.highs_options["output_flag"] = False
    solver.highs_options["log_to_console"] = False
    return solver


def _validate_physical_params(power_mw: float, energy_mwh: float, n_steps: int, dt_hours: float) -> None:
    if power_mw <= 0.0:
        raise ValueError(f"power_mw must be > 0, got {power_mw}")
    if energy_mwh <= 0.0:
        raise ValueError(f"energy_mwh must be > 0, got {energy_mwh}")
    if n_steps < 1:
        raise ValueError(f"n_steps must be >= 1, got {n_steps}")
    if dt_hours <= 0.0:
        raise ValueError(f"dt_hours must be > 0, got {dt_hours}")


def _validate_rte_and_soc(rte: float, soc_init: float, max_daily_cycles: float) -> None:
    if not (0.0 < rte <= 1.0):
        raise ValueError(f"rte must be in (0, 1], got {rte}")
    if not (-_EPS <= soc_init <= 1.0 + _EPS):
        raise ValueError(f"soc_init must be in [0, 1], got {soc_init}")
    if max_daily_cycles < 0.0:
        raise ValueError(f"max_daily_cycles must be >= 0, got {max_daily_cycles}")


class DeterministicBESSSolver:
    """Reusable persistent Pyomo + ``appsi_highs`` deterministic MILP daily BESS solver."""

    def __init__(
        self,
        power_mw: float = 1.0,
        energy_mwh: float = 2.0,
        n_steps: int = 24,
        dt_hours: float = 1.0,
    ) -> None:
        _validate_physical_params(power_mw, energy_mwh, n_steps, dt_hours)
        self.power_mw = float(power_mw)
        self.energy_mwh = float(energy_mwh)
        self.n_steps = int(n_steps)
        self.dt_hours = float(dt_hours)
        # Cache concrete model + AppsiHighs instance per (rte, daily_reset) so matrix coefficients stay static
        self._cache: dict[tuple[float, bool], tuple[pyo.ConcreteModel, AppsiHighs]] = {}

    def _get_model_and_solver(self, rte: float, daily_reset: bool) -> tuple[pyo.ConcreteModel, AppsiHighs]:
        key = (round(float(rte), 12), bool(daily_reset))
        if key in self._cache:
            return self._cache[key]

        eta = float(np.sqrt(rte))
        n = self.n_steps
        dt = self.dt_hours
        p_max = self.power_mw
        e_nom = self.energy_mwh

        m = pyo.ConcreteModel()
        m.T = pyo.RangeSet(0, n - 1)
        m.S_idx = pyo.RangeSet(0, n)

        m.price = pyo.Param(m.T, initialize=0.0, mutable=True)
        m.soc_init = pyo.Param(initialize=0.5, mutable=True)
        m.v_end = pyo.Param(initialize=0.0, mutable=True)
        m.c_deg = pyo.Param(initialize=0.0, mutable=True)
        m.tie_breaker = pyo.Param(initialize=0.0, mutable=True)
        m.max_daily_cycles = pyo.Param(initialize=1.5, mutable=True)

        m.p_ch = pyo.Var(m.T, bounds=(0.0, p_max))
        m.p_dis = pyo.Var(m.T, bounds=(0.0, p_max))
        m.u = pyo.Var(m.T, domain=pyo.Binary)
        m.soc = pyo.Var(m.S_idx, bounds=(0.0, 1.0))

        m.soc_start = pyo.Constraint(expr=m.soc[0] == m.soc_init)
        if daily_reset:
            m.soc_end_fix = pyo.Constraint(expr=m.soc[n] == m.soc_init)

        m.soc_dyn = pyo.Constraint(
            m.T,
            rule=lambda mm, t: mm.soc[t + 1]
            == mm.soc[t] + (eta * mm.p_ch[t] - mm.p_dis[t] / eta) * dt / e_nom,
        )
        m.ch_excl = pyo.Constraint(m.T, rule=lambda mm, t: mm.p_ch[t] <= p_max * mm.u[t])
        m.dis_excl = pyo.Constraint(m.T, rule=lambda mm, t: mm.p_dis[t] <= p_max * (1 - mm.u[t]))
        m.cycle_cap = pyo.Constraint(
            expr=sum(m.p_dis[t] * dt / e_nom for t in m.T) <= m.max_daily_cycles
        )

        # Express terminal value as v_end * E_nom * (soc[T] - soc[0]) so idle action yields 0.0
        m.obj = pyo.Objective(
            expr=sum(
                m.price[t] * (m.p_dis[t] - m.p_ch[t]) * dt
                - (m.c_deg * m.p_dis[t] + 0.5 * m.tie_breaker * (m.p_ch[t] + m.p_dis[t])) * dt
                for t in m.T
            )
            + m.v_end * e_nom * (m.soc[n] - m.soc[0]),
            sense=pyo.maximize,
        )

        solver = _create_appsi_highs()
        self._cache[key] = (m, solver)
        return m, solver

    def solve(
        self,
        forecast_prices: np.ndarray,
        soc_init: float = 0.5,
        v_end: float = 0.0,
        rte: float = 0.85,
        c_deg_eur_mwh: float = 20.0,
        max_daily_cycles: float = 1.5,
        tie_breaker_eur_mwh: float = 0.0,
        daily_reset: bool = False,
    ) -> DailyDispatchResult:
        """Solve one day's deterministic MILP schedule by updating mutable params in-place."""
        prices = np.asarray(forecast_prices, dtype=np.float64)
        if prices.shape != (self.n_steps,):
            raise ValueError(f"Expected forecast_prices shape ({self.n_steps},), got {prices.shape}")
        if not np.all(np.isfinite(prices)):
            raise ValueError("forecast_prices contains non-finite values.")
        _validate_rte_and_soc(rte, soc_init, max_daily_cycles)

        soc0 = float(np.clip(soc_init, 0.0, 1.0))
        m, solver = self._get_model_and_solver(rte=rte, daily_reset=daily_reset)
        for t in range(self.n_steps):
            m.price[t].set_value(float(prices[t]))
        m.soc_init.set_value(soc0)
        m.v_end.set_value(0.0 if daily_reset else float(v_end))
        m.c_deg.set_value(float(c_deg_eur_mwh))
        m.tie_breaker.set_value(float(tie_breaker_eur_mwh))
        m.max_daily_cycles.set_value(float(max_daily_cycles))

        res = solver.solve(m)
        term = _check_optimal_appsi(res.termination_condition, "DeterministicBESSSolver")

        p_ch = np.array([max(0.0, float(pyo.value(m.p_ch[t]))) for t in range(self.n_steps)], dtype=np.float64)
        p_dis = np.array([max(0.0, float(pyo.value(m.p_dis[t]))) for t in range(self.n_steps)], dtype=np.float64)
        u_bin = np.array([float(pyo.value(m.u[t])) for t in range(self.n_steps)], dtype=np.float64)
        soc_prof = np.array([float(pyo.value(m.soc[t])) for t in range(self.n_steps + 1)], dtype=np.float64)
        # Clean tiny solver numerical fuzz (e.g. -1e-16) on exact boundary values
        p_ch[p_ch < 1e-12] = 0.0
        p_dis[p_dis < 1e-12] = 0.0
        soc_prof = np.clip(soc_prof, 0.0, 1.0)
        return DailyDispatchResult(
            p_ch_mw=p_ch,
            p_dis_mw=p_dis,
            u_bin=u_bin,
            soc_profile=soc_prof,
            objective_value=float(pyo.value(m.obj)),
            termination=term,
        )


class StochasticCVaRSolver:
    """Reusable 20-scenario first-stage locked Rockafellar-Uryasev CVaR80 stochastic MILP.

    Maximizes ``E[R_s] + beta * TailMean_{1-alpha}(R_s)``, which equals
    ``E[R_s] - beta * CVaR_alpha(-R_s)``, with ONE unified first-stage physical
    schedule ``(p_ch[t], p_dis[t], u[t], soc[t])`` across all scenarios.
    """

    def __init__(
        self,
        power_mw: float = 1.0,
        energy_mwh: float = 2.0,
        n_steps: int = 24,
        n_scenarios: int = 20,
        dt_hours: float = 1.0,
        alpha: float = 0.80,
        beta: float = 0.50,
    ) -> None:
        _validate_physical_params(power_mw, energy_mwh, n_steps, dt_hours)
        if n_scenarios < 2:
            raise ValueError(f"n_scenarios must be >= 2, got {n_scenarios}")
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if beta < 0.0:
            raise ValueError(f"beta must be >= 0, got {beta}")

        self.power_mw = float(power_mw)
        self.energy_mwh = float(energy_mwh)
        self.n_steps = int(n_steps)
        self.n_scenarios = int(n_scenarios)
        self.dt_hours = float(dt_hours)
        self.alpha = float(alpha)
        self.beta = float(beta)
        self._cache: dict[tuple[float, bool], tuple[pyo.ConcreteModel, AppsiHighs]] = {}

    def _get_model_and_solver(self, rte: float, daily_reset: bool) -> tuple[pyo.ConcreteModel, AppsiHighs]:
        key = (round(float(rte), 12), bool(daily_reset))
        if key in self._cache:
            return self._cache[key]

        eta = float(np.sqrt(rte))
        n = self.n_steps
        n_s = self.n_scenarios
        dt = self.dt_hours
        p_max = self.power_mw
        e_nom = self.energy_mwh
        tail_denom = (1.0 - self.alpha) * float(n_s)

        m = pyo.ConcreteModel()
        m.T = pyo.RangeSet(0, n - 1)
        m.S_idx = pyo.RangeSet(0, n)
        m.K = pyo.RangeSet(0, n_s - 1)

        m.price_scen = pyo.Param(m.K, m.T, initialize=0.0, mutable=True)
        m.soc_init = pyo.Param(initialize=0.5, mutable=True)
        m.v_end = pyo.Param(initialize=0.0, mutable=True)
        m.c_deg = pyo.Param(initialize=0.0, mutable=True)
        m.tie_breaker = pyo.Param(initialize=0.0, mutable=True)
        m.max_daily_cycles = pyo.Param(initialize=1.5, mutable=True)

        # Single first-stage physical schedule shared across all scenarios
        m.p_ch = pyo.Var(m.T, bounds=(0.0, p_max))
        m.p_dis = pyo.Var(m.T, bounds=(0.0, p_max))
        m.u = pyo.Var(m.T, domain=pyo.Binary)
        m.soc = pyo.Var(m.S_idx, bounds=(0.0, 1.0))

        # Rockafellar-Uryasev CVaR auxiliary variables
        m.zeta = pyo.Var(domain=pyo.Reals)
        m.z = pyo.Var(m.K, domain=pyo.NonNegativeReals)

        m.soc_start = pyo.Constraint(expr=m.soc[0] == m.soc_init)
        if daily_reset:
            m.soc_end_fix = pyo.Constraint(expr=m.soc[n] == m.soc_init)

        m.soc_dyn = pyo.Constraint(
            m.T,
            rule=lambda mm, t: mm.soc[t + 1]
            == mm.soc[t] + (eta * mm.p_ch[t] - mm.p_dis[t] / eta) * dt / e_nom,
        )
        m.ch_excl = pyo.Constraint(m.T, rule=lambda mm, t: mm.p_ch[t] <= p_max * mm.u[t])
        m.dis_excl = pyo.Constraint(m.T, rule=lambda mm, t: mm.p_dis[t] <= p_max * (1 - mm.u[t]))
        m.cycle_cap = pyo.Constraint(
            expr=sum(m.p_dis[t] * dt / e_nom for t in m.T) <= m.max_daily_cycles
        )

        # Scenario profit R_k = DA cash - wear/tie_breaker + terminal SOC delta value
        m.R = pyo.Expression(
            m.K,
            rule=lambda mm, k: sum(
                mm.price_scen[k, t] * (mm.p_dis[t] - mm.p_ch[t]) * dt
                - (mm.c_deg * mm.p_dis[t] + 0.5 * mm.tie_breaker * (mm.p_ch[t] + mm.p_dis[t])) * dt
                for t in mm.T
            )
            + mm.v_end * e_nom * (mm.soc[n] - mm.soc[0]),
        )
        m.cvar_link = pyo.Constraint(m.K, rule=lambda mm, k: mm.z[k] >= mm.zeta - mm.R[k])

        mean_r = (1.0 / float(n_s)) * sum(m.R[k] for k in m.K)
        tail_mean = m.zeta - (1.0 / tail_denom) * sum(m.z[k] for k in m.K)
        m.obj = pyo.Objective(expr=mean_r + self.beta * tail_mean, sense=pyo.maximize)

        solver = _create_appsi_highs()
        self._cache[key] = (m, solver)
        return m, solver

    def solve(
        self,
        price_scenarios: np.ndarray,
        soc_init: float = 0.5,
        v_end: float = 0.0,
        rte: float = 0.85,
        c_deg_eur_mwh: float = 20.0,
        max_daily_cycles: float = 1.5,
        tie_breaker_eur_mwh: float = 0.0,
        daily_reset: bool = False,
    ) -> DailyDispatchResult:
        """Solve one day's first-stage locked CVaR80 stochastic MILP."""
        scen = np.asarray(price_scenarios, dtype=np.float64)
        if scen.shape != (self.n_scenarios, self.n_steps):
            raise ValueError(
                f"Expected price_scenarios shape ({self.n_scenarios}, {self.n_steps}), got {scen.shape}"
            )
        if not np.all(np.isfinite(scen)):
            raise ValueError("price_scenarios contains non-finite values.")
        _validate_rte_and_soc(rte, soc_init, max_daily_cycles)

        soc0 = float(np.clip(soc_init, 0.0, 1.0))
        m, solver = self._get_model_and_solver(rte=rte, daily_reset=daily_reset)
        for k in range(self.n_scenarios):
            for t in range(self.n_steps):
                m.price_scen[k, t].set_value(float(scen[k, t]))
        m.soc_init.set_value(soc0)
        m.v_end.set_value(0.0 if daily_reset else float(v_end))
        m.c_deg.set_value(float(c_deg_eur_mwh))
        m.tie_breaker.set_value(float(tie_breaker_eur_mwh))
        m.max_daily_cycles.set_value(float(max_daily_cycles))

        res = solver.solve(m)
        term = _check_optimal_appsi(res.termination_condition, "StochasticCVaRSolver")

        p_ch = np.array([max(0.0, float(pyo.value(m.p_ch[t]))) for t in range(self.n_steps)], dtype=np.float64)
        p_dis = np.array([max(0.0, float(pyo.value(m.p_dis[t]))) for t in range(self.n_steps)], dtype=np.float64)
        u_bin = np.array([float(pyo.value(m.u[t])) for t in range(self.n_steps)], dtype=np.float64)
        soc_prof = np.array([float(pyo.value(m.soc[t])) for t in range(self.n_steps + 1)], dtype=np.float64)
        p_ch[p_ch < 1e-12] = 0.0
        p_dis[p_dis < 1e-12] = 0.0
        soc_prof = np.clip(soc_prof, 0.0, 1.0)
        return DailyDispatchResult(
            p_ch_mw=p_ch,
            p_dis_mw=p_dis,
            u_bin=u_bin,
            soc_profile=soc_prof,
            objective_value=float(pyo.value(m.obj)),
            termination=term,
        )


def compute_rule_quantile_dispatch(
    signal_prices: np.ndarray,
    prior_7d_prices: np.ndarray,
    soc_init: float = 0.5,
    power_mw: float = 1.0,
    energy_mwh: float = 2.0,
    dt_hours: float = 1.0,
    rte: float = 0.85,
    max_daily_cycles: float = 1.5,
    q_low: float = 0.20,
    q_high: float = 0.80,
    daily_reset: bool = False,
) -> DailyDispatchResult:
    """Strictly causal threshold rule baseline using ``<= D-1`` P20/P80 quantiles.

    Uses *signal_prices* (e.g. weekly naive ``D-1`` / ``D-7`` profile) and *prior_7d_prices*
    (realized prices strictly before day ``D``). Never receives day-``D`` realized prices.
    When ``daily_reset=True``, preserves sufficient remaining time and cycle budget to
    return ``soc[T] == soc_init`` causally by end of day.
    """
    sig = np.asarray(signal_prices, dtype=np.float64)
    hist = np.asarray(prior_7d_prices, dtype=np.float64)
    if sig.ndim != 1 or sig.size < 1:
        raise ValueError(f"signal_prices must be a non-empty 1D array, got {sig.shape}")
    if hist.size < 1:
        raise ValueError("prior_7d_prices must be non-empty.")
    if not (0.0 < q_low < q_high < 1.0):
        raise ValueError(f"Require 0 < q_low < q_high < 1, got ({q_low}, {q_high})")
    _validate_rte_and_soc(rte, soc_init, max_daily_cycles)

    eta = float(np.sqrt(rte))
    p_low = float(np.quantile(hist, q_low))
    p_high = float(np.quantile(hist, q_high))
    n = sig.size

    p_ch = np.zeros(n, dtype=np.float64)
    p_dis = np.zeros(n, dtype=np.float64)
    u_bin = np.zeros(n, dtype=np.float64)
    soc_prof = np.zeros(n + 1, dtype=np.float64)
    soc_target = float(np.clip(soc_init, 0.0, 1.0))
    soc = soc_target
    soc_prof[0] = soc
    dis_rem_mwh = float(max_daily_cycles * energy_mwh)

    for t in range(n):
        price_sig = float(sig[t])
        rem_time = float(n - 1 - t) * dt_hours

        # Forced end-of-day catch-up in daily_reset mode so soc[T] == soc_init feasibly
        forced = False
        if daily_reset:
            if soc > soc_target + _EPS:
                req_dis_mwh = (soc - soc_target) * energy_mwh * eta
                if req_dis_mwh >= power_mw * rem_time - _EPS:
                    dis = min(power_mw, req_dis_mwh / dt_hours, dis_rem_mwh / dt_hours)
                    if dis > _EPS:
                        p_dis[t] = dis
                        dis_rem_mwh = max(0.0, dis_rem_mwh - dis * dt_hours)
                        soc = max(0.0, soc - (dis / eta) * dt_hours / energy_mwh)
                    forced = True
            elif soc < soc_target - _EPS:
                req_ch_mwh = (soc_target - soc) * energy_mwh / eta
                if req_ch_mwh >= power_mw * rem_time - _EPS:
                    ch = min(power_mw, req_ch_mwh / dt_hours)
                    if ch > _EPS:
                        p_ch[t] = ch
                        u_bin[t] = 1.0
                        soc = min(1.0, soc + eta * ch * dt_hours / energy_mwh)
                    forced = True

        if not forced:
            if price_sig <= p_low and soc < 1.0 - _EPS:
                max_ch_soc = (1.0 - soc) * energy_mwh / (eta * dt_hours)
                ch_cap = max_ch_soc
                if daily_reset:
                    allowed_above = max(0.0, min(dis_rem_mwh, power_mw * rem_time))
                    max_new_soc = soc_target + allowed_above / (energy_mwh * eta)
                    ch_cap = min(ch_cap, max(0.0, (max_new_soc - soc) * energy_mwh / (eta * dt_hours)))
                ch = min(power_mw, max(0.0, ch_cap))
                if ch > _EPS:
                    p_ch[t] = ch
                    u_bin[t] = 1.0
                    soc = min(1.0, soc + eta * ch * dt_hours / energy_mwh)
            elif price_sig >= p_high and soc > _EPS and dis_rem_mwh > _EPS:
                max_dis_soc = soc * energy_mwh * eta / dt_hours
                dis_cap = min(max_dis_soc, dis_rem_mwh / dt_hours)
                if daily_reset:
                    min_new_soc = soc_target - (power_mw * rem_time) * eta / energy_mwh
                    dis_cap = min(dis_cap, max(0.0, (soc - min_new_soc) * energy_mwh * eta / dt_hours))
                dis = min(power_mw, max(0.0, dis_cap))
                if dis > _EPS:
                    p_dis[t] = dis
                    dis_rem_mwh = max(0.0, dis_rem_mwh - dis * dt_hours)
                    soc = max(0.0, soc - (dis / eta) * dt_hours / energy_mwh)
        soc_prof[t + 1] = soc

    return DailyDispatchResult(
        p_ch_mw=p_ch,
        p_dis_mw=p_dis,
        u_bin=u_bin,
        soc_profile=soc_prof,
        objective_value=0.0,
        termination="heuristic",
    )


def run_rolling_strategy(
    dates: Sequence[str],
    realized_prices: np.ndarray,
    forecast_prices: np.ndarray | None,
    v_end_values: np.ndarray,
    rte: float = 0.85,
    c_deg_eur_mwh: float = 20.0,
    max_daily_cycles: float = 1.5,
    tie_breaker_eur_mwh: float = 0.0,
    power_mw: float = 1.0,
    energy_mwh: float = 2.0,
    dt_hours: float = 1.0,
    soc_init: float = 0.5,
    daily_reset: bool = False,
    scenarios_by_date: dict[str, np.ndarray] | None = None,
    cvar_alpha: float = 0.80,
    cvar_beta: float = 0.50,
    prior_7d_by_date: dict[str, np.ndarray] | None = None,
    q_low: float = 0.20,
    q_high: float = 0.80,
    det_solver: DeterministicBESSSolver | None = None,
    pf_solver: DeterministicBESSSolver | None = None,
    stoch_solver: StochasticCVaRSolver | None = None,
    pf_cache: dict[tuple[Any, ...], tuple[float, float]] | None = None,
) -> dict[str, pd.DataFrame]:
    """Simulate a multi-day rolling (or ``daily_reset``) BESS strategy with dominance audit.

    Modes (mutually exclusive):
    - ``scenarios_by_date`` provided -> 20-scenario CVaR80 stochastic MILP.
    - ``prior_7d_by_date`` provided -> causal P20/P80 ``rule_quantile`` using ``forecast_prices`` as signal.
    - Otherwise -> deterministic MILP using ``forecast_prices``.
    """
    real = np.asarray(realized_prices, dtype=np.float64)
    v_ends = np.asarray(v_end_values, dtype=np.float64)
    n_days, n_steps = real.shape
    if len(dates) != n_days or v_ends.shape != (n_days,):
        raise ValueError("dates, realized_prices, and v_end_values length mismatch.")
    if scenarios_by_date is not None and prior_7d_by_date is not None:
        raise ValueError("Provide either scenarios_by_date or prior_7d_by_date, not both.")
    if scenarios_by_date is None and forecast_prices is None:
        raise ValueError("forecast_prices is required for deterministic and rule_quantile strategies.")
    if dt_hours <= 0.0:
        raise ValueError(f"dt_hours must be > 0, got {dt_hours}")
    if forecast_prices is not None:
        fc = np.asarray(forecast_prices, dtype=np.float64)
        if fc.shape != (n_days, n_steps):
            raise ValueError(f"forecast_prices shape {fc.shape} != realized_prices shape {real.shape}")
    else:
        fc = None

    active_det = det_solver or DeterministicBESSSolver(power_mw=power_mw, energy_mwh=energy_mwh, n_steps=n_steps, dt_hours=dt_hours)
    # Matched-SOC PF benchmark uses tie_breaker=0.0 so it is the exact mathematical upper bound on total_value
    active_pf = pf_solver or active_det
    active_stoch: StochasticCVaRSolver | None = None
    if scenarios_by_date is not None:
        sample_scen = next(iter(scenarios_by_date.values()))
        active_stoch = stoch_solver or StochasticCVaRSolver(
            power_mw=power_mw,
            energy_mwh=energy_mwh,
            n_steps=n_steps,
            n_scenarios=int(sample_scen.shape[0]),
            dt_hours=dt_hours,
            alpha=cvar_alpha,
            beta=cvar_beta,
        )

    cur_soc = float(soc_init)
    daily_records: list[dict[str, Any]] = []
    hourly_records: list[dict[str, Any]] = []

    for d_idx, date_str in enumerate(dates):
        p_real = real[d_idx]
        v_end = 0.0 if daily_reset else float(v_ends[d_idx])
        day_soc_init = float(soc_init) if daily_reset else cur_soc

        if active_stoch is not None and scenarios_by_date is not None:
            res = active_stoch.solve(
                price_scenarios=scenarios_by_date[date_str],
                soc_init=day_soc_init,
                v_end=v_end,
                rte=rte,
                c_deg_eur_mwh=c_deg_eur_mwh,
                max_daily_cycles=max_daily_cycles,
                tie_breaker_eur_mwh=tie_breaker_eur_mwh,
                daily_reset=daily_reset,
            )
            fc_day = scenarios_by_date[date_str].mean(axis=0)
        elif prior_7d_by_date is not None and fc is not None:
            res = compute_rule_quantile_dispatch(
                signal_prices=fc[d_idx],
                prior_7d_prices=prior_7d_by_date[date_str],
                soc_init=day_soc_init,
                power_mw=power_mw,
                energy_mwh=energy_mwh,
                dt_hours=dt_hours,
                rte=rte,
                max_daily_cycles=max_daily_cycles,
                q_low=q_low,
                q_high=q_high,
                daily_reset=daily_reset,
            )
            fc_day = fc[d_idx]
        else:
            assert fc is not None
            res = active_det.solve(
                forecast_prices=fc[d_idx],
                soc_init=day_soc_init,
                v_end=v_end,
                rte=rte,
                c_deg_eur_mwh=c_deg_eur_mwh,
                max_daily_cycles=max_daily_cycles,
                tie_breaker_eur_mwh=tie_breaker_eur_mwh,
                daily_reset=daily_reset,
            )
            fc_day = fc[d_idx]

        day_soc_end = float(res.soc_profile[-1])
        settled = evaluate_dispatch_on_prices(
            p_ch_mw=res.p_ch_mw,
            p_dis_mw=res.p_dis_mw,
            realized_prices=p_real,
            dt_hours=dt_hours,
            c_deg_eur_mwh=c_deg_eur_mwh,
            energy_mwh=energy_mwh,
        )
        total_val = settled["net_profit_eur"] + v_end * energy_mwh * (day_soc_end - day_soc_init)

        # Matched-soc_init single-day PF dominance benchmark (tie_breaker=0.0 exact ceiling)
        pf_key = (
            date_str,
            round(power_mw, 10),
            round(energy_mwh, 10),
            int(n_steps),
            round(dt_hours, 10),
            round(day_soc_init, 10),
            round(v_end, 10),
            round(rte, 10),
            round(c_deg_eur_mwh, 10),
            round(max_daily_cycles, 10),
            bool(daily_reset),
        )
        if pf_cache is not None and pf_key in pf_cache:
            pf_net_val, pf_total_val = pf_cache[pf_key]
        else:
            pf_res = active_pf.solve(
                forecast_prices=p_real,
                soc_init=day_soc_init,
                v_end=v_end,
                rte=rte,
                c_deg_eur_mwh=c_deg_eur_mwh,
                max_daily_cycles=max_daily_cycles,
                tie_breaker_eur_mwh=0.0,
                daily_reset=daily_reset,
            )
            pf_settled = evaluate_dispatch_on_prices(
                p_ch_mw=pf_res.p_ch_mw,
                p_dis_mw=pf_res.p_dis_mw,
                realized_prices=p_real,
                dt_hours=dt_hours,
                c_deg_eur_mwh=c_deg_eur_mwh,
                energy_mwh=energy_mwh,
            )
            pf_net_val = pf_settled["net_profit_eur"]
            pf_total_val = pf_net_val + v_end * energy_mwh * (float(pf_res.soc_profile[-1]) - day_soc_init)
            if pf_cache is not None:
                pf_cache[pf_key] = (pf_net_val, pf_total_val)
        gap = pf_total_val - total_val
        violation = bool(gap < -_DOMINANCE_TOL_EUR)

        daily_records.append(
            {
                "date": date_str,
                "soc_init": day_soc_init,
                "soc_end": day_soc_end,
                "v_end_eur_mwh": v_end,
                "charge_mwh": settled["charge_mwh"],
                "discharge_mwh": settled["discharge_mwh"],
                "gross_da_eur": settled["gross_da_eur"],
                "wear_cost_eur": settled["wear_cost_eur"],
                "net_profit_eur": settled["net_profit_eur"],
                "total_value_eur": total_val,
                "pf_matched_net_profit_eur": pf_net_val,
                "pf_matched_total_value_eur": pf_total_val,
                "dominance_gap_eur": gap,
                "dominance_violation": violation,
                "efc": settled["efc"],
                "termination": res.termination,
            }
        )

        for t in range(n_steps):
            h_gross = float(p_real[t] * (res.p_dis_mw[t] - res.p_ch_mw[t]) * dt_hours)
            h_wear = float(c_deg_eur_mwh * res.p_dis_mw[t] * dt_hours)
            hourly_records.append(
                {
                    "date": date_str,
                    "hour": t,
                    "price_da_eur_mwh": float(p_real[t]),
                    "forecast_price_eur_mwh": float(fc_day[t]),
                    "p_ch_mw": float(res.p_ch_mw[t]),
                    "p_dis_mw": float(res.p_dis_mw[t]),
                    "soc_start": float(res.soc_profile[t]),
                    "soc_end": float(res.soc_profile[t + 1]),
                    "hourly_gross_eur": h_gross,
                    "hourly_wear_eur": h_wear,
                    "hourly_net_eur": h_gross - h_wear,
                }
            )

        if not daily_reset:
            cur_soc = day_soc_end

    return {
        "daily": pd.DataFrame(daily_records),
        "hourly": pd.DataFrame(hourly_records),
    }
