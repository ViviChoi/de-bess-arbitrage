"""Monthly checkpointed ENTSO-E DE_LU client with atomic Parquet cache and SMARD.de fallback."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import pandas as pd
import requests
from dotenv import load_dotenv
from entsoe import EntsoePandasClient

from de_bess.config import resolve_within_repo
from de_bess.smoke_check import _redact_secret

logger = logging.getLogger(__name__)

SERIES_NAMES: tuple[str, ...] = ("da_prices", "load_forecast", "wind_solar_forecast")
_SERIES_RE = re.compile(r"[A-Za-z0-9_-]+")
_MONTH_RE = re.compile(r"(\d{4})-(0[1-9]|1[0-2])")
_SMARD_ALLOWED_HOSTS = frozenset({"www.smard.de"})
_DEFAULT_BACKOFF_BASE_S = 2.0
_DEFAULT_POLITE_PAUSE_S = 0.25
_DEFAULT_MAX_WORKERS = 6


def validate_series_name(series: str) -> str:
    """Strictly validate cache series identifiers against path traversal."""
    if not isinstance(series, str) or not _SERIES_RE.fullmatch(series):
        raise ValueError(f"Invalid series name: {series!r}")
    return series


def validate_month_tag(month: str) -> str:
    """Strictly validate ``YYYY-MM`` month tags."""
    if not isinstance(month, str) or not _MONTH_RE.fullmatch(month):
        raise ValueError(f"Invalid month tag (expected YYYY-MM): {month!r}")
    return month


def generate_month_tags(start_date: str, end_date: str) -> list[str]:
    """Return inclusive-start, exclusive-end ``YYYY-MM`` tags for ``[start_date, end_date)``."""
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    if end <= start:
        raise ValueError(f"end_date ({end_date}) must be after start_date ({start_date})")
    months: list[str] = []
    cur = pd.Timestamp(year=start.year, month=start.month, day=1)
    while cur < end:
        months.append(cur.strftime("%Y-%m"))
        cur = cur + pd.DateOffset(months=1)
    return months


def month_bounds_utc(
    month: str,
    tz: str = "Europe/Berlin",
    margin_hours: int = 2,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Compute UTC ``[start - margin, end + margin]`` query bounds for a local calendar month."""
    tag = validate_month_tag(month)
    if margin_hours < 0:
        raise ValueError(f"margin_hours must be >= 0, got {margin_hours}")
    start_local = pd.Timestamp(f"{tag}-01 00:00:00", tz=tz)
    end_local = start_local + pd.DateOffset(months=1)
    delta = pd.Timedelta(hours=margin_hours)
    return start_local.tz_convert("UTC") - delta, end_local.tz_convert("UTC") + delta


def _utc_month_blocks_for_window(
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Cover ``[start_utc, end_utc]`` with exact ``<= 1`` UTC calendar-month spans."""
    blocks: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    cur = start_utc
    while cur < end_utc:
        next_month_floor = pd.Timestamp(year=cur.year, month=cur.month, day=1, tz="UTC") + pd.DateOffset(
            months=1
        )
        nxt = min(next_month_floor, end_utc)
        blocks.append((cur, nxt))
        cur = nxt
    return blocks


def _assert_safe_cache_target(dest: Path, base_dir: Path) -> Path:
    """Enforce directory containment and refuse leaf symlinks."""
    base_resolved = base_dir.resolve()
    if dest.is_symlink():
        raise ValueError(f"Refusing symlink target: {dest}")
    resolved_dest = resolve_within_repo(dest, base_dir=base_resolved)
    if not resolved_dest.is_relative_to(base_resolved):
        raise ValueError(f"Path escapes cache directory: {dest}")
    return resolved_dest


def write_parquet_atomic(
    df: pd.DataFrame,
    dest: Path,
    base_dir: Path,
    compression: str = "zstd",
    index: bool = True,
) -> Path:
    """Atomically write a Parquet file via temp file + ``os.replace`` with cleanup on error."""
    target = _assert_safe_cache_target(dest, base_dir=base_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False, suffix=".part") as tmp:
            tmp_path = Path(tmp.name)
        df.to_parquet(tmp_path, compression=compression, index=index)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, target)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
    return target


def _normalize_utc_frame(df: pd.DataFrame, numeric_cols: list[str], source: str) -> pd.DataFrame:
    """Convert index to sorted unique UTC timestamps and attach explicit provenance."""
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"Expected DatetimeIndex, got {type(df.index).__name__}")
    if df.index.tz is None:
        raise ValueError("Raw time series index must be timezone-aware before UTC normalization.")
    out = df[numeric_cols].copy()
    for col in numeric_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype("float64")
    out.index = out.index.tz_convert("UTC")
    out.index.name = "timestamp_utc"
    out = out.sort_index()
    if out.index.has_duplicates:
        n_dups = int(out.index.duplicated().sum())
        logger.warning("Aggregating %d duplicate UTC timestamps via mean (source=%s).", n_dups, source)
        out = out.groupby(level=0, sort=True).mean()
    out["data_source"] = source
    return out


def _standardize_entsoe_payload(series: str, payload: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """Map native entsoe-py DE_LU payloads into standardized column schemas."""
    if series == "da_prices":
        if isinstance(payload, pd.Series):
            raw = payload.to_frame(name="price_da_eur_mwh")
        elif isinstance(payload, pd.DataFrame):
            if "Price" in payload.columns:
                raw = payload[["Price"]].rename(columns={"Price": "price_da_eur_mwh"})
            elif payload.shape[1] == 1:
                raw = payload.copy()
                raw.columns = ["price_da_eur_mwh"]
            else:
                raise ValueError(f"Unexpected DA price DataFrame columns: {list(payload.columns)}")
        else:
            raise ValueError(f"Unexpected DA price payload type: {type(payload).__name__}")
        return _normalize_utc_frame(raw, ["price_da_eur_mwh"], source="entsoe")

    if series == "load_forecast":
        if not isinstance(payload, pd.DataFrame) or "Forecasted Load" not in payload.columns:
            cols = list(payload.columns) if isinstance(payload, pd.DataFrame) else type(payload).__name__
            raise ValueError(f"Expected 'Forecasted Load' column, got {cols}")
        raw = payload[["Forecasted Load"]].rename(columns={"Forecasted Load": "load_forecast_mw"})
        return _normalize_utc_frame(raw, ["load_forecast_mw"], source="entsoe")

    if series == "wind_solar_forecast":
        required = {"Solar", "Wind Onshore", "Wind Offshore"}
        if not isinstance(payload, pd.DataFrame) or not required.issubset(payload.columns):
            cols = list(payload.columns) if isinstance(payload, pd.DataFrame) else type(payload).__name__
            raise ValueError(f"Missing wind/solar columns {sorted(required)}; got {cols}")
        raw = payload[["Solar", "Wind Onshore", "Wind Offshore"]].rename(
            columns={
                "Solar": "solar_mw",
                "Wind Onshore": "wind_onshore_mw",
                "Wind Offshore": "wind_offshore_mw",
            }
        )
        return _normalize_utc_frame(
            raw,
            ["solar_mw", "wind_onshore_mw", "wind_offshore_mw"],
            source="entsoe",
        )

    raise ValueError(f"Unsupported series: {series!r}")


def fetch_smard_series(
    url: str,
    value_col: str = "value",
    timeout_s: int = 30,
    max_bytes: int = 10_000_000,
) -> pd.DataFrame:
    """Safely fetch a single public Bundesnetzagentur SMARD.de JSON chart file.

    Enforces HTTPS-only, strict ``www.smard.de`` host allowlist, port 443,
    no URL userinfo, ``allow_redirects=False``, and bounded byte size.
    """
    parsed = urlparse(url)
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError(f"Refusing URL containing userinfo: {parsed.hostname}")
    if parsed.port not in (None, 443):
        raise ValueError(f"Refusing disallowed URL port: {parsed.port}")
    if parsed.scheme != "https" or (parsed.hostname or "").lower() not in _SMARD_ALLOWED_HOSTS:
        raise ValueError(f"Refusing disallowed URL scheme/host: {parsed.scheme}://{parsed.hostname}")

    with requests.get(url, timeout=timeout_s, allow_redirects=False, stream=True) as resp:
        if resp.status_code in {301, 302, 303, 307, 308}:
            raise RuntimeError(f"Refusing unexpected HTTP redirect ({resp.status_code}) from SMARD.de")
        resp.raise_for_status()
        content_length = resp.headers.get("Content-Length")
        if content_length is not None:
            try:
                declared = int(content_length)
            except ValueError:
                raise ValueError(f"Invalid Content-Length header: {content_length!r}") from None
            if declared > max_bytes:
                raise ValueError(f"SMARD response Content-Length {declared} exceeds max_bytes={max_bytes}")

        buf = bytearray()
        for chunk in resp.iter_content(chunk_size=65536):
            if not chunk:
                continue
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise ValueError(f"SMARD response exceeded max_bytes={max_bytes}")

    payload = json.loads(buf.decode("utf-8"))
    rows = payload.get("series") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        raise ValueError("SMARD JSON payload missing 'series' list.")
    timestamps = pd.to_datetime([r[0] for r in rows], unit="ms", utc=True)
    values = [float(r[1]) if r[1] is not None else float("nan") for r in rows]
    df = pd.DataFrame({value_col: values}, index=timestamps)
    df.index.name = "timestamp_utc"
    return _normalize_utc_frame(df, [value_col], source="smard_fallback")


SmardFallbackFn = Callable[[str, str, pd.Timestamp, pd.Timestamp], pd.DataFrame]

_EXPECTED_COLS: dict[str, list[str]] = {
    "da_prices": ["price_da_eur_mwh"],
    "load_forecast": ["load_forecast_mw"],
    "wind_solar_forecast": ["solar_mw", "wind_onshore_mw", "wind_offshore_mw"],
}


def _deduplicate_series(series: str, frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Concatenate monthly UTC frames and resolve overlap duplicates cleanly."""
    combined = pd.concat(frames).sort_index()
    if not combined.index.has_duplicates:
        return combined
    num_cols = _EXPECTED_COLS[series]
    combined = combined.assign(_prio=(combined["data_source"] == "entsoe").astype(int))
    combined = combined.sort_values("_prio", kind="mergesort")
    dup_mask = combined.index.duplicated(keep=False)
    if dup_mask.any():
        dup_slice = combined.loc[dup_mask, num_cols]
        max_diff = float(
            (dup_slice.groupby(level=0).max() - dup_slice.groupby(level=0).min()).max().max()
        )
        if max_diff > 1e-4:
            logger.warning(
                "Overlapping monthly margin values differed for %s (max_diff=%.4f); keeping preferred last row.",
                series,
                max_diff,
            )
    combined = combined.loc[~combined.index.duplicated(keep="last")].drop(columns=["_prio"])
    return combined.sort_index()


class ENTSOEIngestor:
    """Reusable-session, monthly checkpointed ENTSO-E ``DE_LU`` data ingestor."""

    def __init__(
        self,
        cfg: dict[str, Any],
        raw_dir: Path | None = None,
        client: Any | None = None,
        client_factory: Callable[[], Any] | None = None,
        api_secret: str | None = None,
        smard_fallback: SmardFallbackFn | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        backoff_base_s: float = _DEFAULT_BACKOFF_BASE_S,
        polite_pause_s: float = _DEFAULT_POLITE_PAUSE_S,
        max_workers: int = _DEFAULT_MAX_WORKERS,
    ) -> None:
        self.cfg = cfg
        self.zone = str(cfg["project"]["bidding_zone"])
        self.tz = str(cfg["project"]["timezone"])
        self.margin_hours = int(cfg["data"]["margin_hours"])
        self.timeout_s = int(cfg["data"]["http_timeout_seconds"])
        self.max_retries = int(cfg["data"]["max_retries"])
        self.raw_dir = (
            resolve_within_repo(cfg["data"]["raw_dir"])
            if raw_dir is None
            else Path(raw_dir).resolve()
        )
        self._client = client
        self._client_factory = client_factory
        self._api_secret = api_secret
        self._smard_fallback = smard_fallback
        self._sleep = sleep_fn
        self._backoff_base_s = float(backoff_base_s)
        self._polite_pause_s = float(polite_pause_s)
        self._max_workers = max(1, int(max_workers))
        self._lock = threading.Lock()
        self._thread_local = threading.local()
        self.api_calls = 0
        self.cache_hits = 0
        self.fallback_months: list[dict[str, str]] = []
        self._last_live_call = False

    def _load_api_secret(self) -> str:
        with self._lock:
            if self._api_secret:
                return self._api_secret
            env_path = resolve_within_repo(".env")
            load_dotenv(dotenv_path=env_path, override=False)
            raw_token = os.environ.get("ENTSOE_API_KEY")
            token = raw_token.strip() if raw_token else ""
            if not token:
                raise RuntimeError("ENTSOE_API_KEY is missing from environment / .env.")
            self._api_secret = token
            return token

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._client_factory is not None:
            with self._lock:
                if self._client is None:
                    self._client = self._client_factory()
                return self._client
        token = self._load_api_secret()
        with self._lock:
            if self._client is None:
                try:
                    self._client = EntsoePandasClient(api_key=token, timeout=self.timeout_s)
                except Exception as exc:
                    raise RuntimeError(_redact_secret(str(exc), token)) from None
            return self._client

    def _get_worker_client(self) -> Any:
        if self._client_factory is None and self._client is not None:
            return self._client
        worker_client = getattr(self._thread_local, "client", None)
        if worker_client is None:
            if self._client_factory is not None:
                worker_client = self._client_factory()
            else:
                token = self._load_api_secret()
                try:
                    worker_client = EntsoePandasClient(api_key=token, timeout=self.timeout_s)
                except Exception as exc:
                    raise RuntimeError(_redact_secret(str(exc), token)) from None
            self._thread_local.client = worker_client
        return worker_client

    def _cache_path(self, series: str, month: str) -> Path:
        s = validate_series_name(series)
        m = validate_month_tag(month)
        candidate = self.raw_dir / f"{s}_{m}.parquet"
        return _assert_safe_cache_target(candidate, base_dir=self.raw_dir)

    def _read_cache(self, cache_path: Path) -> tuple[pd.DataFrame, str]:
        df = pd.read_parquet(cache_path)
        if "data_source" not in df.columns:
            df["data_source"] = "entsoe"
        if df.index.tz is None:
            raise ValueError(f"Cached raw checkpoint lacks timezone: {cache_path.name}")
        df.index = df.index.tz_convert("UTC")
        df.index.name = "timestamp_utc"
        sources = set(df["data_source"].astype(str).unique())
        source = "smard_fallback" if "smard_fallback" in sources else "entsoe"
        with self._lock:
            self.cache_hits += 1
        return df, source

    def _query_once(self, client: Any, series: str, start_utc: pd.Timestamp, end_utc: pd.Timestamp) -> pd.DataFrame:
        if series == "da_prices":
            payload = client.query_day_ahead_prices(self.zone, start=start_utc, end=end_utc)
        elif series == "load_forecast":
            payload = client.query_load_forecast(self.zone, start=start_utc, end=end_utc)
        elif series == "wind_solar_forecast":
            payload = client.query_wind_and_solar_forecast(self.zone, start=start_utc, end=end_utc)
        else:
            raise ValueError(f"Unsupported series: {series!r}")
        if payload is None or len(payload) == 0:
            raise RuntimeError(f"Empty ENTSO-E response for {series} [{start_utc}..{end_utc}]")
        return _standardize_entsoe_payload(series, payload)

    def _query_span_with_retry(
        self,
        client: Any,
        series: str,
        start_utc: pd.Timestamp,
        end_utc: pd.Timestamp,
        label: str,
    ) -> pd.DataFrame:
        last_err = ""
        for attempt in range(1, self.max_retries + 1):
            try:
                with self._lock:
                    self.api_calls += 1
                    self._last_live_call = True
                return self._query_once(client, series, start_utc, end_utc)
            except Exception as exc:
                last_err = _redact_secret(str(exc), self._api_secret)
                logger.warning(
                    "ENTSO-E attempt %d/%d failed for %s %s: %s",
                    attempt,
                    self.max_retries,
                    series,
                    label,
                    last_err,
                )
                if attempt < self.max_retries:
                    delay = self._backoff_base_s * (2 ** (attempt - 1))
                    if delay > 0.0:
                        self._sleep(delay)
        raise RuntimeError(
            f"ENTSO-E fetch failed for {series} {label} after {self.max_retries} attempts: {last_err}"
        ) from None

    def fetch_month(self, series: str, month: str) -> tuple[pd.DataFrame, str]:
        """Load monthly checkpoint from ``data/raw/`` or fetch from ENTSO-E (with retry & fallback)."""
        s = validate_series_name(series)
        m = validate_month_tag(month)
        if s not in _EXPECTED_COLS:
            raise ValueError(f"Unsupported series: {s!r}")

        cache_path = self._cache_path(s, m)
        if cache_path.exists():
            return self._read_cache(cache_path)

        start_utc, end_utc = month_bounds_utc(m, tz=self.tz, margin_hours=self.margin_hours)
        client = self._ensure_client()

        with self._lock:
            should_pause = self._last_live_call and self._polite_pause_s > 0.0
        if should_pause:
            self._sleep(self._polite_pause_s)

        try:
            df = self._query_span_with_retry(client, s, start_utc, end_utc, label=m)
            write_parquet_atomic(df, cache_path, base_dir=self.raw_dir, compression="zstd", index=True)
            logger.info("Cached %s %s (%d rows, source=entsoe).", s, m, len(df))
            return df, "entsoe"
        except RuntimeError as exc:
            last_err = str(exc)

        if self._smard_fallback is not None:
            fb_raw = self._smard_fallback(s, m, start_utc, end_utc)
            df_fb = _normalize_utc_frame(fb_raw, _EXPECTED_COLS[s], source="smard_fallback")
            df_fb = df_fb.loc[(df_fb.index >= start_utc) & (df_fb.index <= end_utc)].copy()
            if df_fb.empty:
                raise RuntimeError(
                    f"Empty SMARD.de fallback response for {s} {m} [{start_utc}..{end_utc}]"
                ) from None
            write_parquet_atomic(df_fb, cache_path, base_dir=self.raw_dir, compression="zstd", index=True)
            with self._lock:
                self.fallback_months.append({"series": s, "month": m, "reason": last_err})
            logger.warning("Used SMARD.de fallback for %s %s (%d rows).", s, m, len(df_fb))
            return df_fb, "smard_fallback"

        raise RuntimeError(last_err) from None

    def _fetch_missing_batch_live(
        self,
        missing_by_series: dict[str, list[str]],
        cached_frames: dict[str, dict[str, pd.DataFrame]],
    ) -> None:
        """Fetch uncached live months efficiently while writing identical monthly checkpoints.

        - ``da_prices`` is ``@year_limited`` in ``entsoe-py``: query uncached years once
          (falling back to monthly on error) and atomically slice each monthly checkpoint with ±2h margins.
        - ``load_forecast`` and ``wind_solar_forecast`` are ``@month_limited``: cover missing
          ``±2h`` windows with exact ``<= 1`` UTC calendar-month blocks (avoiding redundant 4h tail
          requests per month) and fetch with bounded worker concurrency using thread-local clients.
        """
        # Prime API secret once cleanly before spawning workers (unless using injected client_factory)
        if self._client_factory is None:
            self._load_api_secret()
        tasks: list[tuple[str, str, pd.Timestamp, pd.Timestamp]] = []

        # 1) DA prices grouped by year
        da_missing = missing_by_series.get("da_prices", [])
        da_by_year: dict[str, list[str]] = {}
        for m in da_missing:
            da_by_year.setdefault(m[:4], []).append(m)
        for year, months_y in sorted(da_by_year.items()):
            s_min = min(month_bounds_utc(m, self.tz, self.margin_hours)[0] for m in months_y)
            e_max = max(month_bounds_utc(m, self.tz, self.margin_hours)[1] for m in months_y)
            tasks.append(("da_prices", f"year:{year}", s_min, e_max))

        # 2) Load & wind/solar: union of exact UTC calendar-month blocks covering missing ±2h windows
        for s in ("load_forecast", "wind_solar_forecast"):
            ms = missing_by_series.get(s, [])
            if not ms:
                continue
            spans = [month_bounds_utc(m, self.tz, self.margin_hours) for m in ms]
            # Merge overlapping/adjacent spans before splitting into exact <=1 UTC calendar month blocks
            spans.sort()
            merged_spans: list[tuple[pd.Timestamp, pd.Timestamp]] = []
            for sp_s, sp_e in spans:
                if merged_spans and sp_s <= merged_spans[-1][1]:
                    merged_spans[-1] = (merged_spans[-1][0], max(merged_spans[-1][1], sp_e))
                else:
                    merged_spans.append((sp_s, sp_e))
            for sp_s, sp_e in merged_spans:
                for blk_s, blk_e in _utc_month_blocks_for_window(sp_s, sp_e):
                    tasks.append(
                        (s, f"{blk_s.strftime('%Y-%m-%dT%H')}..{blk_e.strftime('%Y-%m-%dT%H')}", blk_s, blk_e)
                    )

        logger.info(
            "Batch fetching %d ENTSO-E spans across %d workers (max_retries=%d, timeout=%ds).",
            len(tasks),
            min(self._max_workers, max(1, len(tasks))),
            self.max_retries,
            self.timeout_s,
        )

        series_parts: dict[str, list[pd.DataFrame]] = {s: [] for s in SERIES_NAMES}
        # Track completed block intervals for incremental atomic checkpoint flushing
        done_intervals: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {s: [] for s in SERIES_NAMES}
        flushed: dict[str, set[str]] = {s: set() for s in SERIES_NAMES}

        def _interval_covered(s: str, req_s: pd.Timestamp, req_e: pd.Timestamp) -> bool:
            ivs = sorted(done_intervals[s])
            cur_end: pd.Timestamp | None = None
            for iv_s, iv_e in ivs:
                if cur_end is None:
                    if iv_s > req_s:
                        return False
                    cur_end = iv_e
                elif iv_s <= cur_end:
                    if iv_e > cur_end:
                        cur_end = iv_e
                else:
                    return False
                if cur_end >= req_e:
                    return True
            return False

        def _flush_ready(s: str) -> None:
            ms = missing_by_series.get(s, [])
            if not ms or not series_parts[s]:
                return
            combined: pd.DataFrame | None = None
            for m in ms:
                if m in flushed[s]:
                    continue
                req_s, req_e = month_bounds_utc(m, self.tz, self.margin_hours)
                if not _interval_covered(s, req_s, req_e):
                    continue
                if combined is None:
                    combined = _deduplicate_series(s, series_parts[s])
                m_df = combined.loc[(combined.index >= req_s) & (combined.index <= req_e)].copy()
                if m_df.empty:
                    raise RuntimeError(f"Empty sliced monthly checkpoint for {s} {m}")
                cache_path = self._cache_path(s, m)
                write_parquet_atomic(m_df, cache_path, base_dir=self.raw_dir, compression="zstd", index=True)
                cached_frames[s][m] = m_df
                flushed[s].add(m)
                logger.info("Cached %s %s (%d rows, source=entsoe).", s, m, len(m_df))

        def _run_task(task: tuple[str, str, pd.Timestamp, pd.Timestamp]) -> tuple[str, str, pd.Timestamp, pd.Timestamp, pd.DataFrame]:
            s, label, s_utc, e_utc = task
            client = self._get_worker_client()
            t0 = time.monotonic()
            df = self._query_span_with_retry(client, s, s_utc, e_utc, label=label)
            logger.info("Fetched %s %s (%d rows in %.1fs).", s, label, len(df), time.monotonic() - t0)
            return s, label, s_utc, e_utc, df

        with ThreadPoolExecutor(max_workers=min(self._max_workers, max(1, len(tasks)))) as pool:
            futs = [pool.submit(_run_task, t) for t in tasks]
            for fut in as_completed(futs):
                try:
                    s, _label, s_utc, e_utc, df = fut.result()
                except Exception as exc:
                    logger.warning("Batch ENTSO-E span failed: %s", _redact_secret(str(exc), self._api_secret))
                    continue
                series_parts[s].append(df)
                done_intervals[s].append((s_utc, e_utc))
                _flush_ready(s)

        # Fallback cleanly to per-month fetch_month for any un-flushed month (incl. SMARD fallback if configured)
        for s in SERIES_NAMES:
            for m in missing_by_series.get(s, []):
                if m in flushed[s]:
                    continue
                logger.warning("Retrying un-flushed month individually: %s %s", s, m)
                df_m, _ = self.fetch_month(s, m)
                cached_frames[s][m] = df_m
                flushed[s].add(m)

    def fetch_all_months(self, months: list[str] | None = None) -> dict[str, pd.DataFrame]:
        """Fetch and merge all monthly checkpoints for every series in ``SERIES_NAMES``."""
        target_months = (
            months
            if months is not None
            else generate_month_tags(
                str(self.cfg["data"]["start_date"]),
                str(self.cfg["data"]["end_date"]),
            )
        )
        # Injected single mock client (without client_factory) or single-month calls stay sequential.
        if (self._client is not None and self._client_factory is None) or len(target_months) < 2:
            merged: dict[str, pd.DataFrame] = {}
            for series in SERIES_NAMES:
                frames = [self.fetch_month(series, month)[0] for month in target_months]
                merged[series] = _deduplicate_series(series, frames)
            return merged

        cached_frames: dict[str, dict[str, pd.DataFrame]] = {s: {} for s in SERIES_NAMES}
        missing_by_series: dict[str, list[str]] = {s: [] for s in SERIES_NAMES}
        for series in SERIES_NAMES:
            for month in target_months:
                cache_path = self._cache_path(series, month)
                if cache_path.exists():
                    df_m, _ = self._read_cache(cache_path)
                    cached_frames[series][month] = df_m
                else:
                    missing_by_series[series].append(month)

        if any(missing_by_series.values()):
            self._fetch_missing_batch_live(missing_by_series, cached_frames)

        return {
            series: _deduplicate_series(
                series,
                [cached_frames[series][m] for m in target_months],
            )
            for series in SERIES_NAMES
        }

    def telemetry(self) -> dict[str, Any]:
        """Return ingestion cache/API telemetry."""
        with self._lock:
            return {
                "api_calls": int(self.api_calls),
                "cache_hits": int(self.cache_hits),
                "fallback_months": list(self.fallback_months),
            }
