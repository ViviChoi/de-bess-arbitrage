"""Stage 4 hard-gate tests verifying persisted data/processed outputs & invariants."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from de_bess.config import REPO_ROOT, load_config, verify_oos_lock

PROC_DIR = REPO_ROOT / "data" / "processed"

EXPECTED_PARQUETS = (
    "panel_de.parquet",
    "prices_15m_q4_2025_de.parquet",
    "forecasts_de.parquet",
    "ewa_weights_de.parquet",
    "dm_matrix_de.parquet",
    "annual_performance_de.parquet",
    "daily_dispatch_2025_de.parquet",
    "hourly_dispatch_2025_de.parquet",
    "cycling_frontier_de.parquet",
    "de_2024_vs_2025.parquet",
    "q4_15m_uplift_de.parquet",
    "failure_matrix_de.parquet",
    "hypotheses_verdicts.parquet",
)
EXPECTED_JSONS = ("trader_postmortems_de.json", "kpis_summary.json")


def test_all_processed_files_exist_zero_nans_and_under_10mb() -> None:
    for fname in (*EXPECTED_PARQUETS, *EXPECTED_JSONS):
        assert (PROC_DIR / fname).is_file(), f"Missing processed artifact: {fname}"

    for fname in EXPECTED_PARQUETS:
        df = pd.read_parquet(PROC_DIR / fname)
        assert len(df) > 0, f"Empty parquet: {fname}"
        n_null = int(df.isna().sum().sum())
        assert n_null == 0, f"{fname} contains {n_null} NaNs"

    total_bytes = sum(p.stat().st_size for p in PROC_DIR.iterdir() if p.is_file())
    assert total_bytes < 10 * 1024 * 1024, f"data/processed/ exceeds 10 MB: {total_bytes}"

    kpis = json.loads((PROC_DIR / "kpis_summary.json").read_text(encoding="utf-8"))
    sb = kpis["storage_budget"]
    assert sb["data_processed_total_bytes"] == total_bytes
    for fname, sz in sb["file_bytes"].items():
        assert (PROC_DIR / fname).stat().st_size == sz, f"Byte size mismatch for {fname}"


def test_kpis_summary_oos_lock_and_embedded_benchmarks() -> None:
    cfg = load_config()
    expected_sha = verify_oos_lock(cfg, require_frozen=True)
    kpis = json.loads((PROC_DIR / "kpis_summary.json").read_text(encoding="utf-8"))
    assert kpis["oos_lock"]["status"] == "frozen_2024_oos"
    assert kpis["oos_lock"]["sha256"] == expected_sha
    assert "benchmarks_de" in kpis
    assert "revenue_stack_context" in kpis["benchmarks_de"]
    assert kpis["dominance_audit"]["daily_dominance_violations"] == 0
    assert all(c["at_or_below_pf"] for c in kpis["dominance_audit"]["annual_pf_checks"])
    assert len(kpis["q4_15m_uplift"]["non_dst_91d_summary"]) == 4
    assert len(kpis["q4_15m_uplift"]["dst_2025_10_26_rows"]) == 4


def test_annual_daily_hourly_physics_and_dominance_gates() -> None:
    ann = pd.read_parquet(PROC_DIR / "annual_performance_de.parquet")
    assert len(ann) == 40  # 10 strategies x 2 regimes x 2 horizon modes
    assert ann["c_deg_eur_mwh"].dtype == np.float64
    assert ann["max_daily_cycles"].dtype == np.float64
    assert int(ann["daily_dominance_violations"].sum()) == 0
    assert (ann["efc"] <= 365.0 * ann["max_daily_cycles"] + 1e-4).all()
    pf_rows = ann.loc[ann["strategy"] == "perfect_foresight"]
    assert np.allclose(pf_rows["capture_rate_vs_pf"], 1.0, atol=1e-9)

    daily = pd.read_parquet(PROC_DIR / "daily_dispatch_2025_de.parquet")
    assert len(daily) == 365 * 10 * 2 * 2
    assert int(daily["dominance_violation"].sum()) == 0
    assert (daily["dominance_gap_eur"] >= -1e-4).all()
    assert (daily["soc_init"] >= -1e-9).all() and (daily["soc_init"] <= 1.0 + 1e-9).all()
    assert (daily["soc_end"] >= -1e-9).all() and (daily["soc_end"] <= 1.0 + 1e-9).all()
    assert (daily["efc"] <= 1.5 + 1e-6).all()

    hourly = pd.read_parquet(PROC_DIR / "hourly_dispatch_2025_de.parquet")
    assert len(hourly) == 8760 * 5 * 2
    assert (hourly["p_ch_mw"] * hourly["p_dis_mw"] <= 1e-9).all()
    assert (hourly["p_ch_mw"] >= -1e-9).all() and (hourly["p_ch_mw"] <= 1.0 + 1e-9).all()
    assert (hourly["p_dis_mw"] >= -1e-9).all() and (hourly["p_dis_mw"] <= 1.0 + 1e-9).all()
    assert (hourly["soc_start"] >= -1e-9).all() and (hourly["soc_start"] <= 1.0 + 1e-9).all()
    assert (hourly["soc_end"] >= -1e-9).all() and (hourly["soc_end"] <= 1.0 + 1e-9).all()


def test_cycling_frontier_float64_keys_and_monotonicity() -> None:
    fr = pd.read_parquet(PROC_DIR / "cycling_frontier_de.parquet")
    assert fr["c_deg_eur_mwh"].dtype == np.float64
    assert fr["max_daily_cycles"].dtype == np.float64
    assert sorted(fr["c_deg_eur_mwh"].unique().tolist()) == [0.0, 10.0, 20.0, 30.0]
    assert sorted(fr["max_daily_cycles"].unique().tolist()) == [1.0, 1.5, 2.0]
    pf = fr.loc[fr["strategy"] == "perfect_foresight"]
    for c_deg, grp in pf.groupby("c_deg_eur_mwh"):
        g = grp.sort_values("max_daily_cycles")
        # Check BOTH 1.0 -> 1.5 and 1.5 -> 2.0 steps (small rolling myopic carry-over tolerance)
        assert g["net_revenue_eur_mw_yr"].iloc[1] >= g["net_revenue_eur_mw_yr"].iloc[0] - 1.0, (
            f"PF frontier inverted on 1.0->1.5 at c_deg={c_deg}"
        )
        assert g["net_revenue_eur_mw_yr"].iloc[2] >= g["net_revenue_eur_mw_yr"].iloc[1] - 1.0, (
            f"PF frontier inverted on 1.5->2.0 at c_deg={c_deg}"
        )


def test_2024_vs_2025_matches_phase1_eeg51_counts() -> None:
    df = pd.read_parquet(PROC_DIR / "de_2024_vs_2025.parquet")
    assert len(df) == 26
    ann = df.loc[df["period"] == "Annual"].set_index("year")
    assert int(ann.loc[2024, "neg_hours"]) == 457
    assert int(ann.loc[2024, "eeg_blocks_ge4h"]) == 57
    assert int(ann.loc[2024, "eeg_days_ge4h"]) == 56
    assert int(ann.loc[2025, "neg_hours"]) == 576
    assert int(ann.loc[2025, "eeg_blocks_ge4h"]) == 79
    assert int(ann.loc[2025, "eeg_days_ge4h"]) == 78


def test_q4_15m_uplift_failure_matrix_verdicts_and_postmortems() -> None:
    q4 = pd.read_parquet(PROC_DIR / "q4_15m_uplift_de.parquet")
    q_sum = q4.loc[q4["granularity"] == "quarterly_summary"]
    assert len(q_sum) == 4
    assert (q_sum["days"] == 92).all()
    assert (q_sum["steps_15m"] == 8836).all()
    assert (q_sum["steps_60m"] == 2208).all()
    assert set(q_sum["strategy"]) == {"perfect_foresight", "d1_persistence"}
    assert set(q_sum["regime"]) == {"realistic", "ideal"}
    assert q4["rev_60m_nonpositive"].dtype == bool
    assert np.array_equal(q4["rev_60m_nonpositive"].to_numpy(), (q4["rev_60m_eur_mw"] <= 1e-6).to_numpy())
    nonpos_rows = q4.loc[q4["rev_60m_nonpositive"]]
    assert len(nonpos_rows) > 0
    assert (nonpos_rows["uplift_pct"] == 0.0).all()

    fm = pd.read_parquet(PROC_DIR / "failure_matrix_de.parquet")
    assert set(fm["slice_type"]) == {"monthly", "seasonal", "day_type", "weather_regime"}
    assert fm["is_failure"].dtype == bool

    hv = pd.read_parquet(PROC_DIR / "hypotheses_verdicts.parquet")
    assert set(hv["hypothesis_id"]) == {"H1", "H2", "H3", "H4a", "H4b"}
    assert set(hv["verdict"]).issubset({"PASS", "FAIL", "MIXED"})

    pm = json.loads((PROC_DIR / "trader_postmortems_de.json").read_text(encoding="utf-8"))
    assert len(pm["best_days"]) == 3
    assert len(pm["worst_failure_days"]) == 3
    for entry in (*pm["best_days"], *pm["worst_failure_days"]):
        assert len(entry["trader_commentary"]) > 40


def test_no_local_home_path_leaks_in_tracked_files() -> None:
    home_str = str(Path.home())
    proc = subprocess.run(
        ["git", "grep", "-n", home_str],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1, f"Local home path leaked in tracked files:\n{proc.stdout}"
