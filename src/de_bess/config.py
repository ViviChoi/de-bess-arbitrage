"""Repository path containment and YAML configuration loaders."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

_FROZEN_FORECASTING_KEYS = (
    "calibration_years",
    "oos_test_year",
    "lear_short_days",
    "lear_long_days",
    "lear_vanilla_days",
    "lear_ic_criterion",
    "lear_max_iter",
    "lgbm_retrain_days",
    "lgbm_params",
    "ewa_eta",
    "ewa_window_days",
    "ewa_shrinkage",
    "residual_window_days",
    "n_scenarios",
    "quantiles",
)

_FROZEN_OPTIMIZATION_KEYS = (
    "cvar_alpha",
    "cvar_beta",
    "terminal_value_lookback_days",
    "rule_quantile_lookback_days",
    "rule_quantile_low",
    "rule_quantile_high",
    "failure_capture_threshold",
)


def resolve_within_repo(
    path: str | Path,
    base_dir: Path | None = None,
) -> Path:
    """Resolve *path* relative to *base_dir* (default ``REPO_ROOT``) and enforce containment.

    Rejects ``..`` escapes, prefix collisions (e.g. ``/repo_evil``), and symlinks whose
    targets escape *base_dir*.
    """
    root = (REPO_ROOT if base_dir is None else Path(base_dir)).resolve()
    candidate = Path(path)
    resolved = candidate.resolve() if candidate.is_absolute() else (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path escapes allowed root directory: {path!r}")
    return resolved


def load_yaml(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Safely load a YAML mapping contained inside the repository."""
    target = resolve_within_repo(path)
    with target.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path!r}, got {type(data).__name__}")
    return data


def load_config(path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load the project's single-source-of-truth ``config.yaml``."""
    return load_yaml(path)


def load_benchmarks(path: str | Path = "config/benchmarks_de.yaml") -> dict[str, Any]:
    """Load German 2h BESS indicative public benchmark context."""
    return load_yaml(path)


def oos_lock_payload(config: dict[str, Any]) -> dict[str, Any]:
    """Extract canonical modeling hyperparameters covered by the 2024 OOS lock."""
    fc = config["forecasting"]
    opt = config["optimization"]
    return {
        "forecasting": {key: fc[key] for key in _FROZEN_FORECASTING_KEYS},
        "optimization": {key: opt[key] for key in _FROZEN_OPTIMIZATION_KEYS},
    }


def compute_oos_lock_hash(config: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest over the locked 2024 OOS parameters."""
    payload = oos_lock_payload(config)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def verify_oos_lock(config: dict[str, Any], require_frozen: bool = True) -> str:
    """Verify ``config['oos_lock']`` status and canonical SHA-256 digest."""
    lock = config.get("oos_lock")
    if not isinstance(lock, dict):
        raise ValueError("OOS lock section missing from configuration.")
    status = lock.get("status")
    expected = lock.get("sha256")
    if require_frozen and status != "frozen_2024_oos":
        raise ValueError(f"OOS lock must be 'frozen_2024_oos', got {status!r}.")
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(f"OOS lock SHA-256 missing or invalid: {expected!r}.")
    actual = compute_oos_lock_hash(config)
    if actual != expected:
        raise ValueError(
            f"OOS lock SHA-256 mismatch: expected {expected}, computed {actual}."
        )
    return actual
