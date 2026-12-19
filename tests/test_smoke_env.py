"""Offline Task 1 environment, packaging, containment, and toolchain smoke tests."""

from __future__ import annotations

import re
import subprocess
import tomllib
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import quote, quote_plus

import numpy as np
import pandas as pd
import pytest

from de_bess.config import REPO_ROOT, load_benchmarks, load_config, resolve_within_repo
from de_bess.models.lear import AsinhMedianScaler, LEARModel, build_lear_design
from de_bess.smoke_check import (
    _redact_secret,
    _safe_https_download,
    run_entsoe_probe,
    run_milp_smoke,
    run_mlf_lgbm_smoke,
)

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
        pkg = re.sub(r"[-_.]+", "-", match.group(1)).lower()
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
    # Standard + zero-MAD/non-zero-std sparse column (mimicking dawn/night solar)
    scaler = AsinhMedianScaler()
    arr = np.array([[0.0, 10.0], [0.0, 20.0], [0.0, 0.0], [0.0, 0.0], [5.0, 30.0]])
    scaled = scaler.fit_transform(arr)
    assert np.all(np.isfinite(scaled))
    assert scaler.scale_ is not None and scaler.scale_[0] > 0.0
    np.testing.assert_allclose(scaler.scale_[0], np.std(arr[:, 0]))
    inv = scaler.inverse_transform(scaled)
    np.testing.assert_allclose(inv, arr, atol=1e-10)

    df2 = _synthetic_hourly_df(n_days=40, n_exog=2)
    target = pd.Timestamp("2024-02-05")  # Monday (day_of_week == 0)
    x2, y2 = build_lear_design(df2, "Price", ["Exog1", "Exog2"], [target])
    assert x2.shape == (1, LEARModel.expected_n_features(2))
    assert x2.shape[1] == 247
    assert y2 is not None and y2.shape == (1, 24)

    # Assert exact lag column values: D-1, D-2, D-3, D-7 prices; D-1, D-7, D exog; weekday one-hot
    def _day_vals(df: pd.DataFrame, d: pd.Timestamp, col: str) -> np.ndarray:
        return df.loc[d : d + pd.Timedelta(hours=23), col].to_numpy(dtype=np.float64)

    for i, lag in enumerate((1, 2, 3, 7)):
        np.testing.assert_array_equal(x2[0, i * 24 : (i + 1) * 24], _day_vals(df2, target - pd.Timedelta(days=lag), "Price"))
    offset = 96
    for lag in (1, 7, 0):
        for col in ("Exog1", "Exog2"):
            np.testing.assert_array_equal(x2[0, offset : offset + 24], _day_vals(df2, target - pd.Timedelta(days=lag), col))
            offset += 24
    expected_dummies = np.zeros(7, dtype=np.float64)
    expected_dummies[target.day_of_week] = 1.0
    np.testing.assert_array_equal(x2[0, offset : offset + 7], expected_dummies)

    df3 = _synthetic_hourly_df(n_days=40, n_exog=3)
    x3, _ = build_lear_design(df3, "Price", ["Exog1", "Exog2", "Exog3"], [target])
    assert x3.shape == (1, LEARModel.expected_n_features(3))
    assert x3.shape[1] == 319

    # p >= n branch (leak-free per-fold CV): day-D price mutation must yield 0.0 delta
    lear_a = LEARModel(calibration_window=30, criterion="aic", max_iter=1000)
    pred_a = lear_a.forecast_next_day(df3, next_day=target, price_col="Price")
    df3_mut = df3.copy()
    df3_mut.loc[target : target + pd.Timedelta(hours=23), "Price"] += 999.0
    lear_b = LEARModel(calibration_window=30, criterion="aic", max_iter=1000)
    pred_b = lear_b.forecast_next_day(df3_mut, next_day=target, price_col="Price")
    assert pred_a.shape == (24,)
    assert np.all(np.isfinite(pred_a))
    np.testing.assert_array_equal(pred_a, pred_b)

    # Reject wrong column count in predict()
    with pytest.raises(ValueError, match="features"):
        lear_a.predict(x2)


def test_lear_lars_ic_n_gt_p_branch() -> None:
    df = _synthetic_hourly_df(n_days=280, n_exog=2)
    target = pd.Timestamp("2024-10-05")
    model = LEARModel(calibration_window=270, criterion="aic", max_iter=1000)
    pred = model.forecast_next_day(df, next_day=target, price_col="Price")
    assert pred.shape == (24,)
    assert np.all(np.isfinite(pred))
    assert model.active_mask_ is not None
    assert 270 - 7 > int(np.sum(model.active_mask_)) + 1


def _mock_response(status_code: int = 200, headers: dict[str, str] | None = None, chunks: list[bytes] | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.headers = headers or {}
    resp.raise_for_status.return_value = None
    resp.iter_content.return_value = iter(chunks or [b"ok"])
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def test_redact_secret_and_safe_download(tmp_path: Path) -> None:
    secret = "tok+a/b=c&d"
    raw = (
        f"GET https://web-api.tp.entsoe.eu/api?securityToken={secret}&foo=1 "
        f"encoded=securityToken%3D{quote(secret, safe='')}%26foo%3D1 "
        f"plus={quote_plus(secret)}"
    )
    cleaned = _redact_secret(raw, secret)
    for leaked in (secret, quote(secret, safe=""), quote_plus(secret)):
        assert leaked not in cleaned
    assert "[REDACTED]" in cleaned

    allowed = frozenset({"zenodo.org", "files.zenodo.org"})
    dest = tmp_path / "zenodo_DE.csv"

    with pytest.raises(ValueError, match="scheme/host"):
        _safe_https_download("http://zenodo.org/DE.csv", dest, allowed)
    with pytest.raises(ValueError, match="scheme/host"):
        _safe_https_download("https://evil.example/DE.csv", dest, allowed)
    with pytest.raises(ValueError, match="port"):
        _safe_https_download("https://zenodo.org:8443/DE.csv", dest, allowed)
    with pytest.raises(ValueError, match="userinfo"):
        _safe_https_download("https://user:pass@zenodo.org/DE.csv", dest, allowed)

    # Disallowed redirect target rejected
    redir = _mock_response(302, headers={"Location": "https://evil.example/payload"})
    with patch("de_bess.smoke_check.requests.get", return_value=redir):
        with pytest.raises(ValueError, match="scheme/host"):
            _safe_https_download("https://zenodo.org/records/1/files/DE.csv", dest, allowed)

    # Content-Length overflow rejected before writing
    too_big_hdr = _mock_response(200, headers={"Content-Length": "100"})
    with patch("de_bess.smoke_check.requests.get", return_value=too_big_hdr):
        with pytest.raises(ValueError, match="Content-Length"):
            _safe_https_download("https://zenodo.org/records/1/files/DE.csv", dest, allowed, max_bytes=50)

    # Streaming max_bytes overflow cleans up .part file
    stream_big = _mock_response(200, chunks=[b"a" * 30, b"b" * 30])
    with patch("de_bess.smoke_check.requests.get", return_value=stream_big):
        with pytest.raises(ValueError, match="max_bytes"):
            _safe_https_download("https://zenodo.org/records/1/files/DE.csv", dest, allowed, max_bytes=50)
    assert list(tmp_path.glob("*.part")) == []
    assert not dest.exists()


def test_run_entsoe_probe_strips_and_redacts_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    secret = "fake+secret/token=123"
    monkeypatch.setenv("ENTSOE_API_KEY", f"  {secret}  ")
    cfg = load_config()
    captured: dict[str, str] = {}

    class _BoomClient:
        def __init__(self, api_key: str, timeout: int) -> None:
            captured["api_key"] = api_key

        def query_day_ahead_prices(self, *args: object, **kwargs: object) -> pd.Series:
            raise RuntimeError(
                f"boom securityToken={secret} enc=securityToken%3D{quote(secret, safe='')}%26end"
            )

    with patch("de_bess.smoke_check.load_dotenv"), patch(
        "de_bess.smoke_check.EntsoePandasClient", _BoomClient
    ):
        with pytest.raises(RuntimeError) as exc_info:
            run_entsoe_probe(cfg)

    assert captured["api_key"] == secret
    msg = str(exc_info.value)
    assert secret not in msg
    assert quote(secret, safe="") not in msg
    assert "[REDACTED]" in msg

    # Empty slice guard
    class _EmptyClient:
        def __init__(self, api_key: str, timeout: int) -> None:
            pass

        def query_day_ahead_prices(self, *args: object, **kwargs: object) -> pd.Series:
            return pd.Series(dtype=np.float64, index=pd.DatetimeIndex([], tz="Europe/Berlin"))

    with patch("de_bess.smoke_check.load_dotenv"), patch(
        "de_bess.smoke_check.EntsoePandasClient", _EmptyClient
    ):
        with pytest.raises(RuntimeError, match="Empty DA price slice"):
            run_entsoe_probe(cfg)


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
        REPO_ROOT / "LICENSE",
        REPO_ROOT / "Makefile",
        REPO_ROOT / "pyproject.toml",
        REPO_ROOT / "requirements.txt",
        REPO_ROOT / "requirements-pipeline.txt",
        REPO_ROOT / "config.yaml",
        REPO_ROOT / "config" / "benchmarks_de.yaml",
        REPO_ROOT / "docs" / "REFERENCES.md",
        REPO_ROOT / "docs" / "DEVIATIONS.md",
        REPO_ROOT / "reports" / "phase_0.md",
        *sorted((REPO_ROOT / "src").rglob("*.py")),
        *sorted((REPO_ROOT / "tests").rglob("*.py")),
    ]
    for path in scan_paths:
        text = path.read_text(encoding="utf-8")
        assert forbidden not in text, f"Local home path leaked in {path}"
