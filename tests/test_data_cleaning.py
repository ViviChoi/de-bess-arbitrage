"""TDD tests for Task 2 ENTSO-E checkpointed ingestion, DST/gap cleaning, and EEG §51 audit."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import quote

import numpy as np
import pandas as pd
import pytest

from de_bess.config import REPO_ROOT, load_config
from de_bess.data.cleaning import (
    EXPECTED_PANEL_ROWS,
    EXPECTED_Q4_15M_ROWS,
    _fill_series_gaps,
    audit_negative_prices_eeg51,
    build_panel_and_q4_15m,
    validate_physical_bounds,
)
from de_bess.data.entsoe_client import (
    SERIES_NAMES,
    ENTSOEIngestor,
    fetch_smard_series,
    month_bounds_utc,
    validate_month_tag,
    validate_series_name,
    write_parquet_atomic,
)


def _build_synthetic_raw_series() -> dict[str, pd.DataFrame]:
    """Create complete synthetic 2023-2025 UTC raw series matching ENTSO-E DE_LU resolutions."""
    start_utc = pd.Timestamp("2023-01-01 00:00", tz="Europe/Berlin").tz_convert("UTC")
    end_utc = pd.Timestamp("2026-01-01 00:00", tz="Europe/Berlin").tz_convert("UTC")
    cutover_utc = pd.Timestamp("2025-10-01 00:00", tz="Europe/Berlin").tz_convert("UTC")

    idx_15m = pd.date_range(start_utc, end_utc - pd.Timedelta(minutes=15), freq="15min", tz="UTC")
    idx_60m_pre = pd.date_range(start_utc, cutover_utc - pd.Timedelta(hours=1), freq="h", tz="UTC")
    idx_15m_post = pd.date_range(cutover_utc, end_utc - pd.Timedelta(minutes=15), freq="15min", tz="UTC")

    # Deterministic smooth signals anchored to UTC epoch hours so DST values are analytically exact.
    h_pre = (idx_60m_pre - start_utc).total_seconds().to_numpy() / 3600.0
    h_post = (idx_15m_post - start_utc).total_seconds().to_numpy() / 3600.0
    h_15m = (idx_15m - start_utc).total_seconds().to_numpy() / 3600.0

    da_pre = pd.DataFrame(
        {"price_da_eur_mwh": 50.0 + 0.01 * h_pre, "data_source": "entsoe"},
        index=idx_60m_pre,
    )
    # Distinct within-hour quarter offsets [0, 10, 20, 30] -> mean is +15 above base.
    q_offset = np.tile(np.array([0.0, 10.0, 20.0, 30.0]), len(idx_15m_post) // 4)
    da_post = pd.DataFrame(
        {"price_da_eur_mwh": 80.0 + 0.01 * np.floor(h_post) + q_offset, "data_source": "entsoe"},
        index=idx_15m_post,
    )
    da_df = pd.concat([da_pre, da_post]).sort_index()

    load_df = pd.DataFrame(
        {"load_forecast_mw": 50000.0 + 1.0 * h_15m, "data_source": "entsoe"},
        index=idx_15m,
    )
    ws_df = pd.DataFrame(
        {
            "solar_mw": 1000.0 + 0.5 * h_15m,
            "wind_onshore_mw": 10000.0 + 0.25 * h_15m,
            "wind_offshore_mw": 3000.0 + 0.1 * h_15m,
            "data_source": "entsoe",
        },
        index=idx_15m,
    )
    return {
        "da_prices": da_df,
        "load_forecast": load_df,
        "wind_solar_forecast": ws_df,
    }


def test_dst_spring_forward_and_fall_back_exact_handling() -> None:
    cfg = load_config()
    raw = _build_synthetic_raw_series()
    panel, q4_15m, audit = build_panel_and_q4_15m(raw, cfg)

    assert len(panel) == EXPECTED_PANEL_ROWS == 26_304
    assert panel["timestamp_de"].dt.tz is None
    assert panel["timestamp_de"].iloc[0] == pd.Timestamp("2023-01-01 00:00:00")
    assert panel["timestamp_de"].iloc[-1] == pd.Timestamp("2025-12-31 23:00:00")
    assert int(panel.isna().sum().sum()) == 0

    indexed = panel.set_index("timestamp_de")

    # 3 spring-forward events: 2023-03-26, 2024-03-31, 2025-03-30 at 02:00 local -> dst_interp
    spring_dates = ("2023-03-26 02:00:00", "2024-03-31 02:00:00", "2025-03-30 02:00:00")
    for ts_str in spring_dates:
        ts = pd.Timestamp(ts_str)
        assert indexed.loc[ts, "dst_flag"] == "dst_interp"
        assert indexed.loc[ts, "gap_flag"] == "dst_interp"
        expected_price = 0.5 * (
            indexed.loc[ts - pd.Timedelta(hours=1), "price_da_eur_mwh"]
            + indexed.loc[ts + pd.Timedelta(hours=1), "price_da_eur_mwh"]
        )
        np.testing.assert_allclose(indexed.loc[ts, "price_da_eur_mwh"], expected_price, atol=1e-10)
        expected_load = 0.5 * (
            indexed.loc[ts - pd.Timedelta(hours=1), "load_forecast_mw"]
            + indexed.loc[ts + pd.Timedelta(hours=1), "load_forecast_mw"]
        )
        np.testing.assert_allclose(indexed.loc[ts, "load_forecast_mw"], expected_load, atol=1e-10)

    # 3 fall-back events: 2023-10-29, 2024-10-27, 2025-10-26 at 02:00 local -> dst_avg
    start_utc = pd.Timestamp("2023-01-01 00:00", tz="Europe/Berlin").tz_convert("UTC")
    fallback_dates = ("2023-10-29 02:00:00", "2024-10-27 02:00:00", "2025-10-26 02:00:00")
    for ts_str in fallback_dates:
        ts = pd.Timestamp(ts_str)
        assert indexed.loc[ts, "dst_flag"] == "dst_avg"
        assert indexed.loc[ts, "gap_flag"] == "dst_avg"
        utc_first = pd.Timestamp(ts_str).tz_localize("Europe/Berlin", ambiguous=True).tz_convert("UTC")
        utc_second = pd.Timestamp(ts_str).tz_localize("Europe/Berlin", ambiguous=False).tz_convert("UTC")
        assert utc_second - utc_first == pd.Timedelta(hours=1)
        # 8 quarters in raw 15-min load series for both UTC hours of local 02:00
        q_slice = raw["load_forecast"].loc[
            utc_first : utc_second + pd.Timedelta(minutes=45), "load_forecast_mw"
        ]
        assert len(q_slice) == 8
        np.testing.assert_allclose(indexed.loc[ts, "load_forecast_mw"], float(q_slice.mean()), atol=1e-10)

        # Post-cutover 2025-10-26 02:00 DA also averages all 8 quarter-hours
        if ts_str.startswith("2025-10-26"):
            da_8 = raw["da_prices"].loc[
                utc_first : utc_second + pd.Timedelta(minutes=45), "price_da_eur_mwh"
            ]
            assert len(da_8) == 8
            np.testing.assert_allclose(indexed.loc[ts, "price_da_eur_mwh"], float(da_8.mean()), atol=1e-10)
        else:
            h1 = (utc_first - start_utc).total_seconds() / 3600.0
            h2 = (utc_second - start_utc).total_seconds() / 3600.0
            expected_da = 0.5 * ((50.0 + 0.01 * h1) + (50.0 + 0.01 * h2))
            np.testing.assert_allclose(indexed.loc[ts, "price_da_eur_mwh"], expected_da, atol=1e-10)

    assert audit["dst_counts"]["dst_interp"] == 3
    assert audit["dst_counts"]["dst_avg"] == 3
    assert len(q4_15m) == EXPECTED_Q4_15M_ROWS == 8_836


def test_cutover_2025_10_01_hourly_mean_and_q4_15m_retention() -> None:
    cfg = load_config()
    raw = _build_synthetic_raw_series()
    panel, q4_15m, _ = build_panel_and_q4_15m(raw, cfg)

    cutover = pd.Timestamp("2025-10-01 00:00:00")
    pre = panel.loc[panel["timestamp_de"] < cutover]
    post = panel.loc[panel["timestamp_de"] >= cutover]
    assert (pre["da_resolution"] == "60min").all()
    assert (post["da_resolution"] == "15min_agg").all()

    # Check exact mean of [base+0, base+10, base+20, base+30] == base+15 on cutover hour
    cut_utc = pd.Timestamp("2025-10-01 00:00:00", tz="Europe/Berlin").tz_convert("UTC")
    start_utc = pd.Timestamp("2023-01-01 00:00:00", tz="Europe/Berlin").tz_convert("UTC")
    h_cut = (cut_utc - start_utc).total_seconds() / 3600.0
    actual_cut_price = panel.loc[panel["timestamp_de"] == cutover, "price_da_eur_mwh"].iloc[0]
    np.testing.assert_allclose(actual_cut_price, 80.0 + 0.01 * h_cut + 15.0, atol=1e-10)

    # Raw Q4 2025 15-min retention checks
    assert len(q4_15m) == 8_836
    assert int(q4_15m.isna().sum().sum()) == 0
    assert str(q4_15m["timestamp_utc"].dt.tz) == "UTC"
    assert q4_15m["timestamp_de"].dt.tz is None
    assert q4_15m["timestamp_de"].iloc[0] == pd.Timestamp("2025-10-01 00:00:00")
    assert q4_15m["timestamp_de"].iloc[-1] == pd.Timestamp("2025-12-31 23:45:00")
    assert int(q4_15m["is_dst_fallback_second_hour"].sum()) == 4
    fb_rows = q4_15m.loc[q4_15m["is_dst_fallback_second_hour"]]
    assert set(fb_rows["date"].unique()) == {"2025-10-26"}
    assert list(fb_rows["hour"]) == [2, 2, 2, 2]
    assert list(fb_rows["quarter"]) == [0, 1, 2, 3]
    assert set(q4_15m["quarter"].unique()) == {0, 1, 2, 3}


def test_physical_identities_exact() -> None:
    cfg = load_config()
    panel, _, _ = build_panel_and_q4_15m(_build_synthetic_raw_series(), cfg)

    np.testing.assert_allclose(
        panel["wind_total_mw"].to_numpy(),
        (panel["wind_onshore_mw"] + panel["wind_offshore_mw"]).to_numpy(),
        atol=1e-10,
    )
    np.testing.assert_allclose(
        panel["ren_total_mw"].to_numpy(),
        (panel["solar_mw"] + panel["wind_total_mw"]).to_numpy(),
        atol=1e-10,
    )
    np.testing.assert_allclose(
        panel["residual_load_mw"].to_numpy(),
        (panel["load_forecast_mw"] - panel["ren_total_mw"]).to_numpy(),
        atol=1e-10,
    )
    expected_ramp = panel["residual_load_mw"].diff(1).fillna(0.0).to_numpy()
    np.testing.assert_allclose(panel["residual_load_ramp_mw"].to_numpy(), expected_ramp, atol=1e-10)
    assert panel["residual_load_ramp_mw"].iloc[0] == 0.0


def test_gap_classification_short_vs_long() -> None:
    cfg = load_config()
    raw = _build_synthetic_raw_series()

    # Inject a 2h short interior gap (<= 3h) in DA prices on 2024-05-10 10:00..11:00 Berlin
    short_1 = pd.Timestamp("2024-05-10 10:00", tz="Europe/Berlin").tz_convert("UTC")
    short_2 = pd.Timestamp("2024-05-10 11:00", tz="Europe/Berlin").tz_convert("UTC")
    raw["da_prices"] = raw["da_prices"].drop(index=[short_1, short_2])

    # Inject a 5h long interior gap (> 3h) in load forecast on 2024-08-20 06:00..10:00 Berlin
    long_start = pd.Timestamp("2024-08-20 06:00", tz="Europe/Berlin").tz_convert("UTC")
    long_end = pd.Timestamp("2024-08-20 10:45", tz="Europe/Berlin").tz_convert("UTC")
    long_drop = raw["load_forecast"].loc[long_start:long_end].index
    raw["load_forecast"] = raw["load_forecast"].drop(index=long_drop)

    panel, _, audit = build_panel_and_q4_15m(raw, cfg)
    assert int(panel.isna().sum().sum()) == 0
    indexed = panel.set_index("timestamp_de")

    for offset, h in enumerate((10, 11), start=1):
        ts = pd.Timestamp(f"2024-05-10 {h:02d}:00:00")
        assert bool(indexed.loc[ts, "short_gap_interp"]) is True
        assert bool(indexed.loc[ts, "long_gap_flag"]) is False
        assert indexed.loc[ts, "gap_flag"] == "short_gap_interp"
        left_p = indexed.loc[pd.Timestamp("2024-05-10 09:00:00"), "price_da_eur_mwh"]
        right_p = indexed.loc[pd.Timestamp("2024-05-10 12:00:00"), "price_da_eur_mwh"]
        np.testing.assert_allclose(
            indexed.loc[ts, "price_da_eur_mwh"],
            left_p + (offset / 3.0) * (right_p - left_p),
            atol=1e-10,
        )

    for h in range(6, 11):
        ts = pd.Timestamp(f"2024-08-20 {h:02d}:00:00")
        assert bool(indexed.loc[ts, "long_gap_flag"]) is True
        assert indexed.loc[ts, "gap_flag"] == "long_gap_flag"
        # Causal fallback uses D-7 (2024-08-13 same hour) load
        ref = ts - pd.Timedelta(days=7)
        np.testing.assert_allclose(
            indexed.loc[ts, "load_forecast_mw"],
            indexed.loc[ref, "load_forecast_mw"],
            atol=1e-10,
        )

    assert audit["gap_summary"]["short_gap_hours_flagged"] == 2
    assert audit["gap_summary"]["long_gap_hours_flagged"] == 5
    assert len(audit["gap_summary"]["long_gap_events"]) == 1

    # Direct boundary tests: 3h short vs 4h long, plus D-1, ffill, and boundary_bfill (pos == 0)
    idx_u = pd.date_range("2025-01-01 00:00", periods=48, freq="h", tz="UTC")
    arr_3h = np.arange(48, dtype="float64")
    arr_3h[10:13] = np.nan  # exact 3h interior short gap -> linear_interp
    filled_3, s_3, l_3, ev_3 = _fill_series_gaps(arr_3h, idx_u, "Europe/Berlin", "x", short_gap_limit=3)
    assert list(np.flatnonzero(s_3)) == [10, 11, 12]
    assert not l_3.any()
    np.testing.assert_allclose(filled_3[10:13], [10.0, 11.0, 12.0], atol=1e-10)
    assert ev_3[0]["kind"] == "short" and ev_3[0]["fill_method"] == "linear_interp"

    arr_4h = np.arange(48, dtype="float64")
    arr_4h[0:2] = np.nan  # pos == 0 boundary leading gap -> boundary_bfill (+ causal_ffill at pos == 1)
    arr_4h[5:9] = np.nan  # pos < 24 long gap -> causal_ffill
    arr_4h[36:40] = np.nan  # exact 4h interior long gap with pos >= 24 and < 168 -> causal_d1 (refs 12..15)
    filled_4, s_4, l_4, ev_4 = _fill_series_gaps(arr_4h, idx_u, "Europe/Berlin", "x", short_gap_limit=3)
    assert not s_4.any()
    assert int(l_4.sum()) == 10
    np.testing.assert_allclose(filled_4[0:2], [2.0, 2.0], atol=1e-10)
    np.testing.assert_allclose(filled_4[5:9], [4.0, 4.0, 4.0, 4.0], atol=1e-10)
    np.testing.assert_allclose(filled_4[36:40], [12.0, 13.0, 14.0, 15.0], atol=1e-10)
    assert "boundary_bfill" in ev_4[0]["fill_method"]
    assert ev_4[1]["fill_method"] == "causal_ffill"
    assert ev_4[2]["fill_method"] == "causal_d1"


def test_physical_bounds_validation() -> None:
    cfg = load_config()
    bounds = cfg["data"]["bounds"]
    panel, q4_15m, _ = build_panel_and_q4_15m(_build_synthetic_raw_series(), cfg)
    validate_physical_bounds(panel, bounds, q4_15m)

    bad_price = panel.copy()
    bad_price.loc[0, "price_da_eur_mwh"] = -501.0
    with pytest.raises(ValueError, match="price_da_eur_mwh"):
        validate_physical_bounds(bad_price, bounds)

    bad_price_hi = panel.copy()
    bad_price_hi.loc[0, "price_da_eur_mwh"] = 4000.1
    with pytest.raises(ValueError, match="price_da_eur_mwh"):
        validate_physical_bounds(bad_price_hi, bounds)

    bad_load = panel.copy()
    bad_load.loc[0, "load_forecast_mw"] = 0.0
    with pytest.raises(ValueError, match="load_forecast_mw"):
        validate_physical_bounds(bad_load, bounds)

    bad_solar = panel.copy()
    bad_solar.loc[0, "solar_mw"] = -0.1
    with pytest.raises(ValueError, match="solar_mw"):
        validate_physical_bounds(bad_solar, bounds)

    bad_on = panel.copy()
    bad_on.loc[0, "wind_onshore_mw"] = -1.0
    with pytest.raises(ValueError, match="wind_onshore_mw"):
        validate_physical_bounds(bad_on, bounds)

    bad_off = panel.copy()
    bad_off.loc[0, "wind_offshore_mw"] = -1.0
    with pytest.raises(ValueError, match="wind_offshore_mw"):
        validate_physical_bounds(bad_off, bounds)

    bad_q4 = q4_15m.copy()
    bad_q4.loc[0, "price_da_15m_eur_mwh"] = 4001.0
    with pytest.raises(ValueError, match="price_da_15m_eur_mwh"):
        validate_physical_bounds(panel, bounds, bad_q4)

    bad_inf = panel.copy()
    bad_inf.loc[0, "residual_load_mw"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        validate_physical_bounds(bad_inf, bounds)

    bad_q4_inf = q4_15m.copy()
    bad_q4_inf.loc[0, "price_da_15m_eur_mwh"] = -np.inf
    with pytest.raises(ValueError, match="non-finite"):
        validate_physical_bounds(panel, bounds, bad_q4_inf)


def test_eeg51_negative_price_audit_blocks_and_days() -> None:
    ts = pd.date_range("2025-05-01 00:00", periods=48, freq="h")
    prices = np.full(48, 50.0)
    # Day 1: 3h negative streak (hours 10..12) -> NOT >=4h block; 1 zero hour (hour 15)
    prices[10:13] = -5.0
    prices[15] = 0.0
    # Day 1 -> Day 2 cross-midnight 5h negative streak (22, 23, 00, 01, 02) -> >=4h block touching 2 days!
    prices[22:27] = -10.0
    # Day 2: 4h exact negative streak (11..14) -> second >=4h block on Day 2
    prices[35:39] = -2.0

    stats = audit_negative_prices_eeg51(pd.Series(prices), ts, min_consecutive_hours=4)
    assert stats["negative_hours"] == 12
    assert stats["non_positive_hours"] == 13
    assert stats["max_negative_streak_hours"] == 5
    assert stats["blocks_ge_4h"] == 2
    assert stats["hours_in_blocks_ge_4h"] == 9
    assert stats["days_with_block_ge_4h"] == 2  # 2025-05-01 and 2025-05-02
    assert stats["blocks_ge_3h"] == 3
    assert stats["blocks_ge_1h"] == 3


def test_client_validation_atomic_cleanup_cache_hit_and_redaction(tmp_path: Path) -> None:
    # Strict series/month validation rejects traversal & invalid tags
    assert validate_series_name("da_prices") == "da_prices"
    assert validate_month_tag("2025-10") == "2025-10"
    for bad_series in ("../evil", "da/prices", "da prices", "a.b", ""):
        with pytest.raises(ValueError):
            validate_series_name(bad_series)
    for bad_month in ("2025-13", "2025-00", "2025/01", "../2025-01", "25-01"):
        with pytest.raises(ValueError):
            validate_month_tag(bad_month)

    # ±2h UTC margin check across CET/CEST boundary
    s_utc, e_utc = month_bounds_utc("2025-10", tz="Europe/Berlin", margin_hours=2)
    assert s_utc == pd.Timestamp("2025-09-30 20:00:00", tz="UTC")
    assert e_utc == pd.Timestamp("2025-11-01 01:00:00", tz="UTC")

    # Symlink refusal & atomic .part cleanup on write error
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    outside = tmp_path / "outside.parquet"
    outside.write_bytes(b"secret")
    link = raw_dir / "link.parquet"
    link.symlink_to(outside)
    df_small = pd.DataFrame({"x": [1.0]}, index=pd.date_range("2025-01-01", periods=1, freq="h", tz="UTC"))
    with pytest.raises(ValueError):
        write_parquet_atomic(df_small, link, base_dir=raw_dir)

    dest = raw_dir / "broken.parquet"
    with patch("pandas.DataFrame.to_parquet", side_effect=OSError("disk full")):
        with pytest.raises(OSError, match="disk full"):
            write_parquet_atomic(df_small, dest, base_dir=raw_dir)
    assert list(raw_dir.glob("*.part")) == []
    assert not dest.exists()

    # Cache hit = 0 API calls
    cfg = load_config()
    fake_client = MagicMock()
    start_m, end_m = month_bounds_utc("2025-01", tz="Europe/Berlin", margin_hours=2)
    idx_m = pd.date_range(start_m, end_m - pd.Timedelta(hours=1), freq="h", tz="UTC")
    fake_client.query_day_ahead_prices.return_value = pd.Series(50.0, index=idx_m.tz_convert("Europe/Berlin"))
    fake_client.query_load_forecast.return_value = pd.DataFrame(
        {"Forecasted Load": 50000.0}, index=idx_m.tz_convert("Europe/Berlin")
    )
    fake_client.query_wind_and_solar_forecast.return_value = pd.DataFrame(
        {"Solar": 100.0, "Wind Onshore": 1000.0, "Wind Offshore": 500.0},
        index=idx_m.tz_convert("Europe/Berlin"),
    )

    ing1 = ENTSOEIngestor(cfg, raw_dir=raw_dir, client=fake_client, sleep_fn=lambda _: None)
    ing1.fetch_all_months(months=["2025-01"])
    assert ing1.api_calls == len(SERIES_NAMES)
    assert ing1.cache_hits == 0

    fake_client_warm = MagicMock()
    ing2 = ENTSOEIngestor(cfg, raw_dir=raw_dir, client=fake_client_warm, sleep_fn=lambda _: None)
    ing2.fetch_all_months(months=["2025-01"])
    assert ing2.api_calls == 0
    assert ing2.cache_hits == len(SERIES_NAMES)
    fake_client_warm.query_day_ahead_prices.assert_not_called()

    # Error redaction on ENTSO-E failure with no SMARD fallback
    secret = "super+secret/tok=99"
    boom = MagicMock()
    boom.query_day_ahead_prices.side_effect = RuntimeError(
        f"GET failed securityToken={secret} enc=securityToken%3D{quote(secret, safe='')}%26a=1"
    )
    ing_err = ENTSOEIngestor(
        cfg,
        raw_dir=tmp_path / "raw_err",
        client=boom,
        api_secret=secret,
        smard_fallback=None,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(RuntimeError) as exc_info:
        ing_err.fetch_month("da_prices", "2025-02")
    msg = str(exc_info.value)
    assert secret not in msg
    assert quote(secret, safe="") not in msg
    assert "[REDACTED]" in msg
    assert boom.query_day_ahead_prices.call_count == int(cfg["data"]["max_retries"])

    # SMARD fallback URL security & host allowlist
    with pytest.raises(ValueError, match="scheme/host"):
        fetch_smard_series("http://www.smard.de/app/chart_data/4169/DE-LU/index_hour.json")
    with pytest.raises(ValueError, match="scheme/host"):
        fetch_smard_series("https://evil.example/app/chart_data/4169/DE-LU/index_hour.json")
    with pytest.raises(ValueError, match="userinfo"):
        fetch_smard_series("https://user:pass@www.smard.de/app/chart_data/4169/DE-LU/index_hour.json")
    with pytest.raises(ValueError, match="port"):
        fetch_smard_series("https://www.smard.de:8443/app/chart_data/4169/DE-LU/index_hour.json")

    def _mock_http_resp(status: int, headers: dict[str, str] | None = None, chunks: list[bytes] | None = None) -> MagicMock:
        resp = MagicMock()
        resp.status_code = status
        resp.headers = headers or {}
        resp.raise_for_status.return_value = None
        resp.iter_content.return_value = iter(chunks or [])
        resp.__enter__.return_value = resp
        resp.__exit__.return_value = False
        return resp

    smard_url = "https://www.smard.de/app/chart_data/4169/DE-LU/4169_DE-LU_hour_1735689600000.json"
    for redir_code in (301, 302):
        with patch("de_bess.data.entsoe_client.requests.get", return_value=_mock_http_resp(redir_code)):
            with pytest.raises(RuntimeError, match="redirect"):
                fetch_smard_series(smard_url)

    with patch(
        "de_bess.data.entsoe_client.requests.get",
        return_value=_mock_http_resp(200, headers={"Content-Length": "200"}),
    ):
        with pytest.raises(ValueError, match="Content-Length"):
            fetch_smard_series(smard_url, max_bytes=100)

    with patch(
        "de_bess.data.entsoe_client.requests.get",
        return_value=_mock_http_resp(200, chunks=[b"x" * 60, b"y" * 60]),
    ):
        with pytest.raises(ValueError, match="max_bytes"):
            fetch_smard_series(smard_url, max_bytes=100)

    valid_json = b'{"series": [[1735689600000, 42.5], [1735693200000, null]]}'
    with patch(
        "de_bess.data.entsoe_client.requests.get",
        return_value=_mock_http_resp(200, headers={"Content-Length": str(len(valid_json))}, chunks=[valid_json]),
    ):
        smard_df = fetch_smard_series(smard_url, value_col="price_da_eur_mwh")
    assert len(smard_df) == 2
    assert str(smard_df.index.tz) == "UTC"
    assert smard_df["price_da_eur_mwh"].iloc[0] == 42.5
    assert np.isnan(smard_df["price_da_eur_mwh"].iloc[1])
    assert (smard_df["data_source"] == "smard_fallback").all()

    # SMARD fallback invoked ONLY after ENTSO-E exhausts retries and tagged cleanly
    fb_df = pd.DataFrame({"price_da_eur_mwh": 77.0}, index=idx_m)
    fb_mock = MagicMock(return_value=fb_df)
    ing_fb = ENTSOEIngestor(
        cfg,
        raw_dir=tmp_path / "raw_fb",
        client=boom,
        api_secret=secret,
        smard_fallback=fb_mock,
        sleep_fn=lambda _: None,
    )
    res_df, src = ing_fb.fetch_month("da_prices", "2025-02")
    assert src == "smard_fallback"
    assert (res_df["data_source"] == "smard_fallback").all()
    assert fb_mock.call_count == 1

    # SMARD fallback empty-slice guard
    empty_fb = MagicMock(
        return_value=pd.DataFrame(
            {"price_da_eur_mwh": [77.0]},
            index=pd.DatetimeIndex(["2020-01-01 00:00"], tz="UTC"),
        )
    )
    ing_fb_empty = ENTSOEIngestor(
        cfg,
        raw_dir=tmp_path / "raw_fb_empty",
        client=boom,
        api_secret=secret,
        smard_fallback=empty_fb,
        sleep_fn=lambda _: None,
    )
    with pytest.raises(RuntimeError, match="Empty SMARD.de fallback"):
        ing_fb_empty.fetch_month("da_prices", "2025-02")


def test_batch_live_ingestion_flushing_partial_fallback_and_warm_resume(tmp_path: Path) -> None:
    import threading

    cfg = load_config()
    raw_dir = tmp_path / "batch_raw"
    lock = threading.Lock()
    da_spans: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    load_spans: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    ws_spans: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    fail_tail_once = {"done": False}

    def _make_client() -> MagicMock:
        c = MagicMock()

        def _da(zone: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.Series:
            with lock:
                da_spans.append((start, end))
            idx = pd.date_range(start, end, freq="h", tz="UTC")
            return pd.Series(60.0, index=idx.tz_convert("Europe/Berlin"))

        def _load(zone: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
            with lock:
                load_spans.append((start, end))
                # Fail the trailing 1h UTC block (2025-03-01T00..01) so 2025-01 flushes incrementally
                # while 2025-02 falls back cleanly to per-month fetch_month!
                if start == pd.Timestamp("2025-03-01 00:00:00", tz="UTC") and not fail_tail_once["done"]:
                    raise RuntimeError("transient tail outage")
            idx = pd.date_range(start, end, freq="h", tz="UTC")
            return pd.DataFrame({"Forecasted Load": 51000.0}, index=idx.tz_convert("Europe/Berlin"))

        def _ws(zone: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
            with lock:
                ws_spans.append((start, end))
            idx = pd.date_range(start, end, freq="h", tz="UTC")
            return pd.DataFrame(
                {"Solar": 200.0, "Wind Onshore": 1500.0, "Wind Offshore": 600.0},
                index=idx.tz_convert("Europe/Berlin"),
            )

        c.query_day_ahead_prices.side_effect = _da
        c.query_load_forecast.side_effect = _load
        c.query_wind_and_solar_forecast.side_effect = _ws
        return c

    ing = ENTSOEIngestor(
        cfg,
        raw_dir=raw_dir,
        client_factory=_make_client,
        sleep_fn=lambda _: None,
        backoff_base_s=0.0,
        polite_pause_s=0.0,
        max_workers=3,
    )
    # Flip fail_tail_once only once per-month retry starts (inside fetch_month)
    orig_fetch_month = ing.fetch_month

    def _wrapped_fetch_month(series: str, month: str) -> tuple[pd.DataFrame, str]:
        assert series == "load_forecast" and month == "2025-02"
        # 2025-01 MUST already be flushed atomically to disk before per-month retry!
        assert (raw_dir / "load_forecast_2025-01.parquet").exists()
        with lock:
            fail_tail_once["done"] = True
        return orig_fetch_month(series, month)

    ing.fetch_month = _wrapped_fetch_month  # type: ignore[method-assign]
    merged = ing.fetch_all_months(months=["2025-01", "2025-02"])

    assert set(merged.keys()) == set(SERIES_NAMES)
    # DA prices fetched in 1 single yearly span covering both 2025-01 and 2025-02 (±2h)
    assert len(da_spans) == 1
    assert da_spans[0] == (
        pd.Timestamp("2024-12-31 21:00:00", tz="UTC"),
        pd.Timestamp("2025-03-01 01:00:00", tz="UTC"),
    )
    # Wind/solar fetched in 4 exact <=1 UTC calendar-month blocks (leading 3h, Jan, Feb, trailing 1h)
    assert len(ws_spans) == 4
    assert fail_tail_once["done"] is True
    assert len(list(raw_dir.glob("*.parquet"))) == 6

    # Warm resume: 0 API calls, 6 cache hits, factory never invoked
    warm_factory = MagicMock(side_effect=AssertionError("should not construct client on warm cache"))
    ing_warm = ENTSOEIngestor(
        cfg,
        raw_dir=raw_dir,
        client_factory=warm_factory,
        sleep_fn=lambda _: None,
    )
    ing_warm.fetch_all_months(months=["2025-01", "2025-02"])
    assert ing_warm.api_calls == 0
    assert ing_warm.cache_hits == 6
    warm_factory.assert_not_called()


def test_persisted_processed_parquets_invariants() -> None:
    panel_path = REPO_ROOT / "data" / "processed" / "panel_de.parquet"
    q4_path = REPO_ROOT / "data" / "processed" / "prices_15m_q4_2025_de.parquet"
    assert panel_path.exists(), f"Missing {panel_path}"
    assert q4_path.exists(), f"Missing {q4_path}"

    assert panel_path.stat().st_size < 3_000_000
    assert q4_path.stat().st_size < 500_000

    panel = pd.read_parquet(panel_path)
    assert len(panel) == 26_304
    assert panel["timestamp_de"].dt.tz is None
    assert panel["timestamp_de"].iloc[0] == pd.Timestamp("2023-01-01 00:00:00")
    assert panel["timestamp_de"].iloc[-1] == pd.Timestamp("2025-12-31 23:00:00")
    assert int(panel.isna().sum().sum()) == 0
    validate_physical_bounds(panel, load_config()["data"]["bounds"])

    np.testing.assert_allclose(
        panel["wind_total_mw"].to_numpy(),
        (panel["wind_onshore_mw"] + panel["wind_offshore_mw"]).to_numpy(),
        atol=1e-10,
    )
    np.testing.assert_allclose(
        panel["ren_total_mw"].to_numpy(),
        (panel["solar_mw"] + panel["wind_total_mw"]).to_numpy(),
        atol=1e-10,
    )
    np.testing.assert_allclose(
        panel["residual_load_mw"].to_numpy(),
        (panel["load_forecast_mw"] - panel["ren_total_mw"]).to_numpy(),
        atol=1e-10,
    )
    np.testing.assert_allclose(
        panel["residual_load_ramp_mw"].to_numpy(),
        panel["residual_load_mw"].diff(1).fillna(0.0).to_numpy(),
        atol=1e-10,
    )

    assert int(panel["timestamp_de"].duplicated().sum()) == 0
    assert int((panel["dst_flag"] == "dst_interp").sum()) == 3
    assert int((panel["dst_flag"] == "dst_avg").sum()) == 3

    q4 = pd.read_parquet(q4_path)
    assert len(q4) == 8_836
    assert int(q4.isna().sum().sum()) == 0
    assert str(q4["timestamp_utc"].dt.tz) == "UTC"
    assert q4["timestamp_de"].dt.tz is None
    assert int(q4["timestamp_utc"].duplicated().sum()) == 0
    assert int(q4["timestamp_de"].duplicated().sum()) == 4
    assert int(q4["is_dst_fallback_second_hour"].sum()) == 4
    validate_physical_bounds(panel, load_config()["data"]["bounds"], q4)

    # Exact cross-table agreement on 2025-10-01 00:00 cutover and 2025-10-26 02:00 DST fall-back
    p_cut = panel.loc[panel["timestamp_de"] == pd.Timestamp("2025-10-01 00:00:00"), "price_da_eur_mwh"].iloc[0]
    q_cut = q4.loc[
        q4["timestamp_de"].between("2025-10-01 00:00:00", "2025-10-01 00:45:00"),
        "price_da_15m_eur_mwh",
    ]
    assert len(q_cut) == 4
    np.testing.assert_allclose(p_cut, float(q_cut.mean()), atol=1e-10)

    p_fb = panel.loc[panel["timestamp_de"] == pd.Timestamp("2025-10-26 02:00:00"), "price_da_eur_mwh"].iloc[0]
    q_fb = q4.loc[(q4["date"] == "2025-10-26") & (q4["hour"] == 2), "price_da_15m_eur_mwh"]
    assert len(q_fb) == 8
    np.testing.assert_allclose(p_fb, float(q_fb.mean()), atol=1e-10)
