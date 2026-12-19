"""ENTSO-E DE_LU checkpointed ingestion, cleaning, and EEG §51 audit package."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, str] = {
    "ENTSOEIngestor": "de_bess.data.entsoe_client",
    "SERIES_NAMES": "de_bess.data.entsoe_client",
    "fetch_smard_series": "de_bess.data.entsoe_client",
    "month_bounds_utc": "de_bess.data.entsoe_client",
    "validate_month_tag": "de_bess.data.entsoe_client",
    "validate_series_name": "de_bess.data.entsoe_client",
    "write_parquet_atomic": "de_bess.data.entsoe_client",
    "EXPECTED_PANEL_ROWS": "de_bess.data.cleaning",
    "EXPECTED_Q4_15M_ROWS": "de_bess.data.cleaning",
    "audit_negative_prices_eeg51": "de_bess.data.cleaning",
    "build_panel_and_q4_15m": "de_bess.data.cleaning",
    "compute_year_summary": "de_bess.data.cleaning",
    "run_pipeline": "de_bess.data.cleaning",
    "validate_physical_bounds": "de_bess.data.cleaning",
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = import_module(module_name)
    return getattr(mod, name)
