"""Repository path containment and YAML configuration loaders."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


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
