"""Offline Task 1 environment, packaging, containment, and toolchain smoke tests."""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from de_bess.config import REPO_ROOT, load_benchmarks, load_config, resolve_within_repo
from de_bess.models.lear import AsinhMedianScaler, LEARModel, build_lear_design
from de_bess.smoke_check import run_milp_smoke, run_mlf_lgbm_smoke

_PIN_RE = re.compile(r"([A-Za-z0-9_.-]+)==([0-9]+(?:\.[0-9]+)*)")
_EXPECTED_WEB = {"numpy", "pandas", "plotly", "pyarrow", "streamlit"}
_EXPECTED_PIPE = {
    "entsoe-py",
    "highspy",
    "lightgbm",
    "mlforecast",
    "pyomo",
    "pytest",
    "python-dotenv",
    "pyyaml",
    "requests",
    "scikit-learn",
    "scipy",
    "statsmodels",
}


def _parse_req(path: Path) -> set[str]:
    lines = [
        ln.strip()
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert lines, f"{path.name} must not be empty"
    pkgs: set[str] = set()
    for ln in lines:
        match = _PIN_RE.fullmatch(ln)
        assert match is not None, f"Non-exact PEP-440 pin in {path.name}: {ln!r}"
        pkg = match.group(1).lower()
        assert pkg not in pkgs, f"Duplicate package in {path.name}: {pkg}"
        pkgs.add(pkg)
    return pkgs


def test_requirements_dual_isolation() -> None:
    web = _parse_req(REPO_ROOT / "requirements.txt")
    pipe = _parse_req(REPO_ROOT / "requirements-pipeline.txt")
    assert web == _EXPECTED_WEB
    assert pipe == _EXPECTED_PIPE
    assert web.isdisjoint(pipe)


def test_pyproject_metadata() -> None:
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert data["build-system"]["requires"] == ["setuptools>=77.0"]
    assert data["project"]["dependencies"] == []
    assert data["project"]["requires-python"] == ">=3.11,<3.12"
    assert data["project"]["license"] == "MIT"


def test_config_and_benchmarks_schema() -> None:
    cfg = load_config()
    assert cfg["project"]["bidding_zone"] == "DE_LU"
    assert cfg["project"]["timezone"] == "Europe/Berlin"
    assert cfg["battery"]["power_mw"] == 1.0
    assert cfg["battery"]["energy_mwh"] == 2.0
    assert cfg["battery"]["regimes"]["ideal"]["round_trip_efficiency"] == 0.90
    assert cfg["battery"]["regimes"]["ideal"]["c_deg_eur_mwh"] == 0.0
    assert cfg["battery"]["regimes"]["realistic"]["round_trip_efficiency"] == 0.85
    assert cfg["battery"]["regimes"]["realistic"]["c_deg_eur_mwh"] == 20.0
    assert cfg["battery"]["sensitivity_grid"]["c_deg_eur_mwh"] == [0.0, 10.0, 20.0, 30.0]
    assert cfg["battery"]["sensitivity_grid"]["max_daily_cycles"] == [1.0, 1.5, 2.0]
    assert cfg["forecasting"]["n_scenarios"] == 20
    assert cfg["optimization"]["cvar_alpha"] == 0.80
    assert cfg["optimization"]["solver"] == "appsi_highs"

    bench = load_benchmarks()
    assert bench["unit"] == "EUR/MW/year"
    assert bench["revenue_stack_context"]["da_only_arbitrage"]["indicative_range"] is True
    assert bench["revenue_stack_context"]["full_stack_reference"]["indicative_range"] is True


def test_resolve_within_repo_guards(tmp_path: Path) -> None:
    root = tmp_path / "repo"
    sibling = tmp_path / "repo_evil"
    root.mkdir()
    sibling.mkdir()
    (root / "ok.txt").write_text("ok", encoding="utf-8")
    outside = sibling / "secret.txt"
    outside.write_text("no", encoding="utf-8")
    link = root / "escape"
    link.symlink_to(outside)

    assert resolve_within_repo("ok.txt", base_dir=root) == (root / "ok.txt").resolve()
    with pytest.raises(ValueError):
        resolve_within_repo("../repo_evil/secret.txt", base_dir=root)
    with pytest.raises(ValueError):
        resolve_within_repo(outside, base_dir=root)
    with pytest.raises(ValueError):
        resolve_within_repo("escape", base_dir=root)


def test_milp_and_mlf_smokes() -> None:
    cfg = load_config()
    milp = run_milp_smoke(cfg)
    assert "optimal" in milp["termination"]
    assert milp["abs_error_eur"] < 1e-6

    mlf = run_mlf_lgbm_smoke()
    assert mlf["n_predictions"] == 24
    assert mlf["all_finite"] is True


def _synthetic_hourly_df(n_days: int = 100, n_exog: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2024-01-01", periods=n_days * 24, freq="h")
    hours = idx.hour.to_numpy()
    load = 50000.0 + 8000.0 * np.sin(2.0 * np.pi * (hours - 7) / 24.0) + rng.normal(0, 800, len(idx))
    solar = np.maximum(0.0, np.sin(2.0 * np.pi * (hours - 6) / 24.0)) * 12000.0
    wind = 15000.0 + 5000.0 * np.cos(2.0 * np.pi * np.arange(len(idx)) / 72.0) + rng.normal(0, 500, len(idx))
    price = 60.0 + 0.002 * (load - solar - wind) + rng.normal(0, 4.0, len(idx))
    data: dict[str, np.ndarray] = {"Price": price, "Exog1": load, "Exog2": solar}
    if n_exog == 3:
        data["Exog3"] = wind
    return pd.DataFrame(data, index=idx)


def test_clean_room_lear_dimensions_scaling_and_causality() -> None:
    scaler = AsinhMedianScaler()
    arr = np.array([[0.0, 10.0], [0.0, 20.0], [0.0, 30.0]])
    inv = scaler.inverse_transform(scaler.fit_transform(arr))
    np.testing.assert_allclose(inv, arr, atol=1e-10)

    df2 = _synthetic_hourly_df(n_days=40, n_exog=2)
    target = pd.Timestamp("2024-02-05")
    x2, _ = build_lear_design(df2, "Price", ["Exog1", "Exog2"], [target])
    assert x2.shape == (1, LEARModel.expected_n_features(2))
    assert x2.shape[1] == 247

    df3 = _synthetic_hourly_df(n_days=40, n_exog=3)
    x3, _ = build_lear_design(df3, "Price", ["Exog1", "Exog2", "Exog3"], [target])
    assert x3.shape == (1, LEARModel.expected_n_features(3))
    assert x3.shape[1] == 319

    # Day-D price mutation must change day-D LEAR forecast by strictly 0.0
    lear_a = LEARModel(calibration_window=30, criterion="aic", max_iter=1000)
    pred_a = lear_a.forecast_next_day(df3, next_day=target, price_col="Price")
    df3_mut = df3.copy()
    df3_mut.loc[target : target + pd.Timedelta(hours=23), "Price"] += 999.0
    lear_b = LEARModel(calibration_window=30, criterion="aic", max_iter=1000)
    pred_b = lear_b.forecast_next_day(df3_mut, next_day=target, price_col="Price")
    assert pred_a.shape == (24,)
    assert np.all(np.isfinite(pred_a))
    np.testing.assert_array_equal(pred_a, pred_b)


def test_git_ignores_and_no_local_home_paths() -> None:
    for rel in (".env", "references/", "data/raw/"):
        proc = subprocess.run(
            ["git", "check-ignore", "-q", rel],
            cwd=REPO_ROOT,
            check=False,
        )
        assert proc.returncode == 0, f"{rel} must be gitignored"

    forbidden = "/Users" + "/"
    scan_paths = [
        REPO_ROOT / "Makefile",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "config.yaml",
        REPO_ROOT / "config" / "benchmarks_de.yaml",
        REPO_ROOT / "docs" / "REFERENCES.md",
        REPO_ROOT / "docs" / "DEVIATIONS.md",
        *sorted((REPO_ROOT / "src").rglob("*.py")),
        *sorted((REPO_ROOT / "tests").rglob("*.py")),
    ]
    for path in scan_paths:
        text = path.read_text(encoding="utf-8")
        assert forbidden not in text, f"Local home path leaked in {path}"
