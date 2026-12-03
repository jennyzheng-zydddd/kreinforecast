"""Price data layer: live API pulls, per-metal fallback, unit normalization.

Providers (tried in order, per metal):
    1. Metal Sentinel via RapidAPI  (primary; no tin coverage)
    2. Metals-API style timeseries  (optional secondary, only if METALS_API_KEY is set)

Fallback chain per metal (each metal degrades on its own):
    LIVE       a provider answered this run (newest window at least)
    CACHED     no provider answered; last good pull from the on-disk store
    REFERENCE  deterministic synthetic series (clearly labelled, not market data)

Free-tier protection for Metal Sentinel (7,500 req/month, 60/min):
    * incremental on-disk store: after the first backfill, a refresh only pulls
      the last few days (usually 1 request per metal)
    * process-wide limiter (per-minute window + persisted daily budget)
    * st.cache_data(ttl=1h) on top, so reruns never hit the API
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import threading
import time
from collections import deque
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import requests
import streamlit as st
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import config
from config import KG_PER_UNIT, PROVIDER_UNIT_ALIASES, DisplayMode, MetalSpec, Unit

FILES_VERSION = "2026-12-02d"   # must match app.py; all four .py files ship together
STATUS_LIVE = "live"
STATUS_CACHED = "cached"
STATUS_REFERENCE = "reference"
STATUS_MISSING = "missing"          # macro only: never replaced by synthetic data
STATUS_ANCHORS = "anchors"          # backup: a few real anchor prices, days between interpolated

PROVIDER_SENTINEL = "metal_sentinel"
PROVIDER_METALS_API = "metals_api"
PROVIDER_LABELS = {PROVIDER_SENTINEL: "Metal Sentinel (RapidAPI)", PROVIDER_METALS_API: "Metals-API"}


class ProviderError(RuntimeError):
    """A provider cannot serve this symbol right now (plan, rate limit, outage, bad data)."""


class SentinelHistoryDown(ProviderError):
    """The history endpoint itself is broken for a symbol (provider-side), quotes may still work."""


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Shared resources
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def get_http_session() -> requests.Session:
    """One pooled HTTP session for the whole server process."""
    session = requests.Session()
    retry = Retry(
        total=2,
        backoff_factor=0.5,
        status_forcelist=(500, 502, 503, 504),  # 429 is NOT retried: degrade instead
        allowed_methods=frozenset({"GET", "POST"}),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": "commodity-forecast-streamlit/1.1"})
    return session


class RequestBudget:
    """Process-wide limiter: rolling per-minute window + daily cap persisted to disk."""

    def __init__(self, path: Path, per_minute: int, per_day: int):
        self.path, self.per_minute, self.per_day = path, per_minute, per_day
        self._lock = threading.Lock()
        self._recent: deque[float] = deque()
        self._day, self._count = self._load()

    def _load(self) -> tuple[str, int]:
        try:
            data = json.loads(self.path.read_text())
            return str(data["day"]), int(data["count"])
        except Exception:
            return _utcnow().date().isoformat(), 0

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"day": self._day, "count": self._count}))
        except OSError:
            pass

    def _roll(self) -> None:
        today = _utcnow().date().isoformat()
        if today != self._day:
            self._day, self._count = today, 0

    def acquire(self) -> None:
        with self._lock:
            self._roll()
            if self._count >= self.per_day:
                raise ProviderError(f"daily request budget reached ({self.per_day}); "
                                    "using stored data until tomorrow (UTC)")
            now = time.monotonic()
            while self._recent and now - self._recent[0] > 60:
                self._recent.popleft()
            if len(self._recent) >= self.per_minute:
                wait = 60 - (now - self._recent[0]) + 0.05
                if wait > 20:  # don't freeze the UI for long; degrade instead
                    raise ProviderError("per-minute request limit reached; try Refresh shortly")
                time.sleep(max(wait, 0))
            self._recent.append(time.monotonic())
            self._count += 1
            self._save()

    def headroom(self) -> int:
        """Requests still allowed in the current rolling minute (and today)."""
        with self._lock:
            self._roll()
            now = time.monotonic()
            while self._recent and now - self._recent[0] > 60:
                self._recent.popleft()
            return min(self.per_minute - len(self._recent), self.per_day - self._count)

    def usage(self) -> dict[str, Any]:
        with self._lock:
            self._roll()
            return {"day": self._day, "used": self._count, "limit": self.per_day}


@st.cache_resource(show_spinner=False)
def get_sentinel_budget() -> RequestBudget:
    return RequestBudget(Path(config.DISK_CACHE_DIR) / "sentinel_budget.json",
                         config.SENTINEL_MAX_PER_MINUTE, config.SENTINEL_DAILY_BUDGET)


# --------------------------------------------------------------------------- #
# On-disk store (per provider, per metal): native-unit daily prices + metadata
# --------------------------------------------------------------------------- #
def _store_paths(provider: str, metal_key: str) -> tuple[Path, Path]:
    base = Path(config.DISK_CACHE_DIR) / provider
    return base / f"{metal_key}.csv", base / f"{metal_key}.meta.json"


def read_store(provider: str, metal_key: str) -> tuple[Optional[pd.Series], dict[str, Any]]:
    csv_path, meta_path = _store_paths(provider, metal_key)
    meta: dict[str, Any] = {}
    try:
        meta = json.loads(meta_path.read_text())
    except Exception:
        pass
    if not csv_path.exists():
        return None, meta
    try:
        df = pd.read_csv(csv_path, parse_dates=["date"], index_col="date")
        series = df["price"].astype(float).dropna().sort_index()
        return (series if len(series) else None), meta
    except Exception:
        return None, meta


def write_store(provider: str, metal_key: str, series: pd.Series, meta: dict[str, Any]) -> None:
    csv_path, meta_path = _store_paths(provider, metal_key)
    try:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = csv_path.with_suffix(".tmp")
        series.rename("price").to_csv(tmp, index_label="date")
        tmp.replace(csv_path)                      # atomic swap: no half-written files
        meta_path.write_text(json.dumps(meta, indent=2))
    except OSError:
        pass  # read-only filesystems just skip persistence


# --------------------------------------------------------------------------- #
# Unit helpers
# --------------------------------------------------------------------------- #
def convert_unit(values, from_unit: str, to_unit: str):
    """Convert a price-per-unit between USD/MT, USD/lb, USD/troy oz and USD/kg."""
    if from_unit == to_unit:
        return values
    factor = KG_PER_UNIT[to_unit] / KG_PER_UNIT[from_unit]
    return values * factor


def _map_unit(raw: Any) -> Optional[str]:
    if raw in (None, ""):
        return None
    return PROVIDER_UNIT_ALIASES.get(str(raw).strip().upper().replace("-", "_"))


def _sanity_ratio(native_prices: pd.Series, spec: MetalSpec) -> float:
    return float(np.median(native_prices)) / spec.reference_anchor


def _within_sanity(native_prices: pd.Series, spec: MetalSpec) -> bool:
    r = _sanity_ratio(native_prices, spec)
    f = config.SENTINEL_UNIT_SANITY_FACTOR
    return 1.0 / f <= r <= f


# --------------------------------------------------------------------------- #
# Provider 1: Metal Sentinel (RapidAPI)
# --------------------------------------------------------------------------- #
def _sentinel_get(path: str, params: dict[str, Any]) -> Any:
    s = config.sentinel_settings()
    if not s["api_key"]:
        raise ProviderError(config.describe_missing_secret("METAL_SENTINEL_API_KEY"))
    get_sentinel_budget().acquire()
    try:
        resp = get_http_session().get(
            f"{s['base_url'].rstrip('/')}{path}",
            params=params,
            headers={"x-rapidapi-key": s["api_key"], "x-rapidapi-host": s["host"]},
            timeout=config.HTTP_TIMEOUT_SECONDS,
        )
    except requests.exceptions.RetryError as exc:
        raise ProviderError("Metal Sentinel server error (HTTP 5xx, still failing after retries)") from exc
    except requests.RequestException as exc:
        raise ProviderError(f"network error ({type(exc).__name__})") from exc

    if resp.status_code == 429:
        raise ProviderError("rate limited by RapidAPI (HTTP 429)")
    if resp.status_code in (401, 403):
        raise ProviderError(f"key rejected or not subscribed to Metal Sentinel (HTTP {resp.status_code})")
    if resp.status_code >= 400:
        raise ProviderError(f"HTTP {resp.status_code}")
    try:
        payload = resp.json()
    except ValueError as exc:
        raise ProviderError("non-JSON response") from exc
    # Metal Sentinel reports validation/upstream errors as HTTP 200 + {"error": "..."}
    if isinstance(payload, dict) and payload.get("error"):
        err = str(payload["error"])
        if "SQLSTATE" in err or "relation" in err:
            raise SentinelHistoryDown(f"Metal Sentinel's server cannot serve this history right now "
                                      f"(provider-side database error: {err[:90]})")
        raise ProviderError(f"provider error: {err[:160]}")
    return payload


def _rows(payload: Any) -> list[dict]:
    if isinstance(payload, list):
        return [r for r in payload if isinstance(r, dict)]
    if isinstance(payload, dict):
        for key in ("results", "data", "history", "prices", "items"):
            val = payload.get(key)
            if isinstance(val, list):
                return [r for r in val if isinstance(r, dict)]
            if isinstance(val, dict):          # e.g. {"results": {"rows": [...]}}
                return _rows(val)
    return []


def _row_time(row: dict) -> Optional[pd.Timestamp]:
    for key in ("timestamp", "time", "t"):
        v = row.get(key)
        if isinstance(v, (int, float)) and math.isfinite(v) and v > 0:
            secs = v / 1000.0 if v > 1e12 else v       # tolerate milliseconds
            return pd.Timestamp(secs, unit="s", tz="UTC")
    for key in ("originalTime", "date", "datetime", "day"):
        v = row.get(key)
        if v:
            try:
                ts = pd.Timestamp(v)
                return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            except (ValueError, TypeError):
                continue
    return None


def _row_price(row: dict) -> Optional[float]:
    for key in ("close", "mid", "price", "value", "rate"):
        v = row.get(key)
        if isinstance(v, (int, float)) and math.isfinite(v) and v > 0:
            return float(v)
    bid, ask = row.get("bid"), row.get("ask")
    if isinstance(bid, (int, float)) and isinstance(ask, (int, float)) and bid > 0 and ask > 0:
        return (bid + ask) / 2.0
    return None


def _windows(start: date, end: date, newest_first: bool = True) -> list[tuple[date, date]]:
    """Split [start, end] into spans of at most SENTINEL_WINDOW_DAYS (<= 30 rows each)."""
    out, cursor = [], end
    span = timedelta(days=config.SENTINEL_WINDOW_DAYS - 1)
    while cursor >= start:
        lo = max(start, cursor - span)
        out.append((lo, cursor))
        cursor = lo - timedelta(days=1)
    return out if newest_first else out[::-1]


def _unix(d: date, end_of_day: bool = False) -> int:
    dt = datetime(d.year, d.month, d.day, tzinfo=timezone.utc)
    if end_of_day:
        dt += timedelta(days=1, seconds=-1)
    return int(dt.timestamp())


def _sentinel_history_window(symbol: str, lo: date, hi: date) -> list[dict]:
    payload = _sentinel_get(config.sentinel_settings()["history_path"], {
        "symbol": symbol,
        "currency": config.SENTINEL_CURRENCY,
        "startTime": _unix(lo),
        "endTime": _unix(hi, end_of_day=True),
        "limit": config.SENTINEL_WINDOW_DAYS,
    })
    return _rows(payload)


def _sentinel_quote_unit(symbol: str) -> Optional[str]:
    """One-off /api/metal-quote call to learn the unit when history rows omit it."""
    rows = _rows(_sentinel_get(config.sentinel_settings()["quote_path"],
                               {"symbol": symbol, "currency": config.SENTINEL_CURRENCY}))
    for r in rows:
        if r.get("unit"):
            return str(r["unit"])
    return None


def _sentinel_quote(spec: MetalSpec) -> tuple[pd.Timestamp, float, str]:
    """Latest live quote converted to the metal's native unit: (UTC day, price, raw unit)."""
    rows = _rows(_sentinel_get(config.sentinel_settings()["quote_path"],
                               {"symbol": spec.sentinel_symbol, "currency": config.SENTINEL_CURRENCY}))
    if not rows:
        raise ProviderError(f"empty quote for {spec.sentinel_symbol}")
    row = rows[0]
    price, ts, unit_raw = _row_price(row), _row_time(row), str(row.get("unit") or "")
    unit = _map_unit(unit_raw) or spec.sentinel_default_unit
    if price is None or ts is None:
        raise ProviderError(f"quote for {spec.sentinel_symbol} has no usable price/time")
    native = float(convert_unit(price, unit, spec.native_unit))
    if not _within_sanity(pd.Series([native]), spec):
        raise ProviderError(f"quote unit check failed for {spec.sentinel_symbol} ({native:,.0f} {spec.native_unit})")
    return ts.tz_convert(None).normalize(), native, unit_raw


def _sentinel_from_quotes(spec: MetalSpec, reason: str) -> tuple[pd.Series, dict[str, Any]]:
    """History endpoint down: save today's live quote and use the saved daily quotes.

    Returns the series if enough business days are stored, otherwise raises with
    the live price and progress in the message (so the UI explains it).
    """
    day, price, unit_raw = _sentinel_quote(spec)
    stored, meta = read_store(PROVIDER_SENTINEL, spec.key)
    point = pd.Series({day: price}, dtype=float)
    merged = point if stored is None else pd.concat([stored, point])
    merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    now = _iso(_utcnow())
    write_store(PROVIDER_SENTINEL, spec.key, merged, {
        **meta, "provider": PROVIDER_SENTINEL, "symbol": spec.sentinel_symbol,
        "unit_raw": unit_raw or meta.get("unit_raw"), "last_success": now,
        "history_endpoint": f"down since at least {meta.get('history_endpoint_down_since', day.date().isoformat())}",
        "history_endpoint_down_since": meta.get("history_endpoint_down_since", day.date().isoformat()),
    })
    n_bd = len(merged.asfreq(config.FORECAST_FREQ).dropna()) if len(merged) else 0
    if n_bd >= config.MIN_CONTEXT_POINTS:
        return merged, {"symbol": spec.sentinel_symbol, "as_of": now,
                        "note": f"history endpoint down; using {n_bd} saved daily quotes"}
    raise ProviderError(
        f"{reason}. Live quote today: {price:,.2f} {spec.native_unit}. Saving one quote per day: "
        f"{n_bd}/{config.MIN_CONTEXT_POINTS} business days collected so far (history switches back "
        "automatically when Metal Sentinel fixes the endpoint)")


def _fetch_sentinel(spec: MetalSpec, start: date, end: date) -> tuple[pd.Series, dict[str, Any]]:
    """Incremental pull: only ranges not already in the store, newest first.

    Returns (merged native-unit series, meta). Raises ProviderError if the newest
    window cannot be fetched, so the caller can fall back to CACHED.
    """
    symbol = spec.sentinel_symbol
    if not symbol:
        raise ProviderError(f"{spec.name} is not covered by Metal Sentinel")

    stored, meta = read_store(PROVIDER_SENTINEL, spec.key)
    # Which ranges are missing? Always re-pull the recent overlap for revisions.
    ranges: list[tuple[date, date]] = []
    if stored is not None and len(stored):
        first, last = stored.index[0].date(), stored.index[-1].date()
        recent_from = max(start, last - timedelta(days=config.SENTINEL_OVERLAP_DAYS))
        ranges.append((recent_from, end))
        if first > start + timedelta(days=7):           # history requested further back
            ranges.append((start, first - timedelta(days=1)))
    else:
        ranges.append((start, end))
    windows = [w for lo, hi in ranges for w in _windows(lo, hi)]

    raw_rows: list[dict] = []
    partial_note = None
    budget = get_sentinel_budget()
    # Windows needed to reach MIN_CONTEXT_POINTS business days (~7/5 calendar days each)
    essential = math.ceil(config.MIN_CONTEXT_POINTS * 7 / 5 / config.SENTINEL_WINDOW_DAYS)
    for i, (lo, hi) in enumerate(windows):
        # Older history is "nice to have": pause it while keeping room for other
        # metals' newest windows; it resumes on the next refresh.
        if i >= essential and budget.headroom() <= config.SENTINEL_RESERVED_HEADROOM:
            partial_note = (f"history download paused at {hi.isoformat()} to stay within the "
                            "per-minute limit; it continues on the next refresh")
            break
        try:
            raw_rows.extend(_sentinel_history_window(symbol, lo, hi))
        except SentinelHistoryDown as exc:
            if i == 0:
                return _sentinel_from_quotes(spec, str(exc))
            partial_note = f"backfill stopped at {hi.isoformat()} ({exc}); continues on next refresh"
            break
        except ProviderError as exc:
            if i == 0 or (stored is None and i < essential):
                raise                                   # newest / minimum data unavailable
            partial_note = f"backfill stopped at {hi.isoformat()} ({exc}); continues on next refresh"
            break

    points: dict[pd.Timestamp, float] = {}
    row_units: set[str] = set()
    for row in raw_rows:
        ts, price = _row_time(row), _row_price(row)
        if ts is None or price is None:
            continue
        points[ts.tz_convert(None).normalize()] = price   # one point per UTC day, last wins
        if row.get("unit"):
            row_units.add(str(row["unit"]))
    if not points and stored is None:
        raise ProviderError(f"no usable rows returned for {symbol}")

    new = pd.Series(points, dtype=float).sort_index()

    # ---- unit resolution: row unit -> remembered unit -> quote endpoint -> inference
    unit_raw = next(iter(row_units)) if len(row_units) == 1 else None
    if len(row_units) > 1:
        raise ProviderError(f"mixed units in response: {sorted(row_units)}")
    unit_raw = unit_raw or meta.get("unit_raw")
    unit_note = ""
    if not unit_raw and len(new):
        try:
            unit_raw = _sentinel_quote_unit(symbol)
        except ProviderError:
            unit_raw = None
    api_unit = _map_unit(unit_raw)
    if unit_raw and not api_unit:
        raise ProviderError(f"unrecognised unit '{unit_raw}' for {symbol}")
    if not api_unit and len(new):
        candidates = [spec.sentinel_default_unit, Unit.USD_LB, Unit.USD_OZT, Unit.USD_MT, Unit.USD_KG]
        scored = sorted(
            {u: abs(math.log(_sanity_ratio(convert_unit(new, u, spec.native_unit), spec))) for u in candidates}.items(),
            key=lambda kv: kv[1],
        )
        api_unit = scored[0][0]
        unit_note = f"unit not stated by provider; inferred {api_unit}"

    if len(new):
        new_native = convert_unit(new, api_unit, spec.native_unit)
        if not _within_sanity(new_native, spec):
            raise ProviderError(
                f"unit check failed: {symbol} converts to ~{float(np.median(new_native)):,.0f} "
                f"{spec.native_unit} (unit '{unit_raw or api_unit}'); check sentinel_default_unit"
            )
        merged = new_native if stored is None else pd.concat([stored, new_native])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()
    else:
        merged = stored

    now = _iso(_utcnow())
    meta_out = {
        "provider": PROVIDER_SENTINEL, "symbol": symbol,
        "unit_raw": unit_raw or meta.get("unit_raw"), "unit_mapped": api_unit or meta.get("unit_mapped"),
        "last_success": now, "requests_this_pull": len(windows) if partial_note is None else None,
    }
    write_store(PROVIDER_SENTINEL, spec.key, merged, meta_out)
    notes = "; ".join(n for n in (partial_note, unit_note) if n)
    return merged, {"symbol": symbol, "note": notes, "as_of": now}


# --------------------------------------------------------------------------- #
# Backup: /historical-points anchors (only when no real daily data is available)
# --------------------------------------------------------------------------- #
def _anchor_price(a: Any) -> Optional[float]:
    """mid if > 0; else (ask + bid) / 2 if both > 0; else ask, bid or close."""
    if not isinstance(a, dict):
        return None

    def pos(key: str) -> Optional[float]:
        v = a.get(key)
        return float(v) if isinstance(v, (int, float)) and math.isfinite(v) and v > 0 else None

    if pos("mid"):
        return pos("mid")
    if pos("ask") and pos("bid"):
        return (pos("ask") + pos("bid")) / 2.0
    for key in ("ask", "bid", "close"):
        if pos(key):
            return pos(key)
    return None


def _sentinel_anchor_points(spec: MetalSpec, at: Optional[datetime] = None) -> tuple[pd.Series, str]:
    """Real anchor prices (native unit) from /historical-points, oldest first, plus raw unit."""
    if not spec.sentinel_symbol:
        raise ProviderError(f"{spec.name} is not covered by Metal Sentinel")
    ts = int((at or _utcnow()).timestamp())
    payload = _sentinel_get(config.sentinel_settings()["points_path"],
                            {"symbol": spec.sentinel_symbol, "currency": config.SENTINEL_CURRENCY,
                             "timestamp": ts})
    if not isinstance(payload, dict):
        raise ProviderError("historical-points returned an unexpected payload")
    points: dict[pd.Timestamp, float] = {}
    units: set[str] = set()
    for key in config.SENTINEL_ANCHOR_KEYS:
        a = payload.get(key)
        price, when = _anchor_price(a), _row_time(a) if isinstance(a, dict) else None
        if price is None or when is None:
            continue
        points[when.tz_convert(None).normalize()] = price
        if a.get("unit"):
            units.add(str(a["unit"]))
    if len(points) < config.MIN_ANCHOR_POINTS:
        raise ProviderError(f"historical-points returned only {len(points)} usable anchors")
    if len(units) > 1:
        raise ProviderError(f"mixed units across anchors: {sorted(units)}")
    unit_raw = next(iter(units)) if units else (read_store(PROVIDER_SENTINEL, spec.key)[1].get("unit_raw") or "")
    unit = _map_unit(unit_raw) or spec.sentinel_default_unit
    series = convert_unit(pd.Series(points, dtype=float).sort_index(), unit, spec.native_unit)
    if not _within_sanity(series, spec):
        raise ProviderError(f"anchor unit check failed ({float(series.median()):,.0f} {spec.native_unit})")
    return series, unit_raw


def series_from_anchors(anchors: pd.Series) -> pd.Series:
    """Business-day grid between the first and last anchor, log-linear between anchors.

    Anchor days keep their exact real prices; every other day is interpolated
    (geometric, so percentage moves are spread evenly). Not market data.
    """
    anchors = anchors[anchors > 0].sort_index()
    grid = pd.bdate_range(anchors.index[0], anchors.index[-1])
    idx = grid.union(anchors.index)
    logp = np.log(anchors.reindex(idx)).interpolate(method="time")
    return np.exp(logp).reindex(grid).dropna().astype(float)


def _anchor_result(spec: MetalSpec, start: date, reason: str, now: str) -> dict[str, Any]:
    anchors, unit_raw = _sentinel_anchor_points(spec)
    full = series_from_anchors(anchors)
    series = full[full.index >= pd.Timestamp(start)]
    if len(series) < config.MIN_CONTEXT_POINTS:
        raise ProviderError(f"anchor span too short ({len(series)} business days)")
    in_window = anchors[anchors.index >= pd.Timestamp(start)]
    listed = ", ".join(f"{d.date()}: {v:,.2f}" for d, v in anchors.items())
    msg = (f"{reason}. Backup in use: {len(anchors)} real anchor prices from /historical-points "
           f"({listed} {spec.native_unit}); the {len(series) - len(in_window)} days between them are "
           "interpolated, not market data")
    res = _result(spec, series, STATUS_ANCHORS, "Metal Sentinel /historical-points (interpolated anchors)",
                  msg, now, PROVIDER_SENTINEL, spec.sentinel_symbol, now)
    res["anchors"] = [{"date": d.date().isoformat(), "price": round(float(v), 4)} for d, v in anchors.items()]
    res["interpolated_share"] = round(1 - len(in_window) / len(series), 4)
    return res


# --------------------------------------------------------------------------- #
# Provider 2: Metals-API style timeseries (optional secondary, e.g. for tin)
# --------------------------------------------------------------------------- #
def _parse_metals_api_rate(day_rates: dict[str, Any], spec: MetalSpec) -> Optional[float]:
    direct = day_rates.get(f"USD{spec.api_symbol}")
    if direct is not None:
        return float(direct)
    raw = day_rates.get(spec.api_symbol)
    if raw in (None, 0):
        return None
    raw = float(raw)
    return 1.0 / raw if spec.api_inverted else raw


def _fetch_metals_api(spec: MetalSpec, start: date, end: date) -> tuple[pd.Series, dict[str, Any]]:
    settings = config.metals_api_settings()
    if not settings["api_key"]:
        raise ProviderError("no METALS_API_KEY set (optional secondary source)")
    session = get_http_session()
    points: dict[pd.Timestamp, float] = {}
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(chunk_start + timedelta(days=config.API_MAX_SPAN_DAYS - 1), end)
        try:
            resp = session.get(
                f"{settings['base_url'].rstrip('/')}/timeseries",
                params={"access_key": settings["api_key"], "base": "USD", "symbols": spec.api_symbol,
                        "start_date": chunk_start.isoformat(), "end_date": chunk_end.isoformat()},
                timeout=config.HTTP_TIMEOUT_SECONDS,
            )
        except requests.RequestException as exc:
            raise ProviderError(f"network error ({type(exc).__name__})") from exc
        if resp.status_code == 429:
            raise ProviderError("rate limited (HTTP 429)")
        if resp.status_code >= 400:
            raise ProviderError(f"HTTP {resp.status_code}")
        try:
            payload = resp.json()
        except ValueError as exc:
            raise ProviderError("non-JSON response") from exc
        if payload.get("success") is False:
            err = payload.get("error") or {}
            raise ProviderError(str(err.get("info") or err.get("type") or "provider error"))
        for day, day_rates in (payload.get("rates") or {}).items():
            if isinstance(day_rates, dict):
                price = _parse_metals_api_rate(day_rates, spec)
                if price is not None and np.isfinite(price) and price > 0:
                    points[pd.Timestamp(day)] = price
        chunk_start = chunk_end + timedelta(days=1)

    if not points:
        raise ProviderError(f"symbol {spec.api_symbol} returned no data")
    series = convert_unit(pd.Series(points, dtype=float).sort_index(), spec.api_unit, spec.native_unit)
    now = _iso(_utcnow())
    write_store(PROVIDER_METALS_API, spec.key, series,
                {"provider": PROVIDER_METALS_API, "symbol": spec.api_symbol, "last_success": now})
    return series, {"symbol": spec.api_symbol, "note": "", "as_of": now}


# --------------------------------------------------------------------------- #
# Reference (synthetic) series
# --------------------------------------------------------------------------- #
def _reference_series(spec: MetalSpec, start: date, end: date) -> pd.Series:
    """Deterministic geometric random walk so the UI works offline / without keys."""
    idx = pd.bdate_range(start, end)
    seed = int(hashlib.sha256(spec.key.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    shocks = rng.standard_t(df=5, size=len(idx)) * spec.reference_daily_vol * 0.775
    path = spec.reference_anchor * np.exp(np.cumsum(shocks) - shocks.cumsum()[-1])
    return pd.Series(path, index=idx, dtype=float)


# --------------------------------------------------------------------------- #
# Public fetch API
# --------------------------------------------------------------------------- #
def _to_business_days(series: pd.Series) -> pd.Series:
    """Clean DatetimeIndex (tz-naive, midnight), business-day frequency, forward-filled."""
    s = series.copy()
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_convert(None)
    s.index = idx.normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s = s[np.isfinite(s.values) & (s.values > 0)]
    return s.asfreq(config.FORECAST_FREQ).ffill().dropna().astype(float)


def _providers_for(spec: MetalSpec) -> list[str]:
    order = []
    if spec.sentinel_symbol:
        order.append(PROVIDER_SENTINEL)
    order.append(PROVIDER_METALS_API)
    return order


def _result(spec: MetalSpec, series: pd.Series, status: str, source: str, message: str,
            as_of: str, provider: Optional[str], symbol: Optional[str], fetched_at: str) -> dict[str, Any]:
    return {
        "metal": spec.key,
        "series": series,
        "status": status,
        "source": source,
        "message": message,
        "as_of": as_of,
        "last_obs_date": series.index[-1].date().isoformat(),
        "fetched_at": fetched_at,
        "unit": spec.native_unit,
        "provider": provider,
        "symbol": symbol,
    }


@st.cache_data(ttl=config.CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_history_cached(metal_key: str, lookback_days: int, refresh_nonce: int) -> dict[str, Any]:
    """Cached worker behind fetch_history(); see there for the contract."""
    spec = config.METALS[metal_key]
    end = date.today()
    start = end - timedelta(days=lookback_days)
    now = _iso(_utcnow())
    errors: list[str] = []

    try:
        fetchers = {PROVIDER_SENTINEL: _fetch_sentinel, PROVIDER_METALS_API: _fetch_metals_api}
        for provider in _providers_for(spec):
            label = PROVIDER_LABELS[provider]
            try:
                raw, info = fetchers[provider](spec, start, end)
                series = _to_business_days(raw)
                series = series[series.index >= pd.Timestamp(start)]
                if len(series) < config.MIN_CONTEXT_POINTS:
                    raise ProviderError(f"only {len(series)} business days available so far "
                                        f"(need {config.MIN_CONTEXT_POINTS})")
                msg = f"Live pull OK ({info['symbol']})" + (f"; {info['note']}" if info["note"] else "")
                return _result(spec, series, STATUS_LIVE, label, msg, info["as_of"],
                               provider, info["symbol"], now)
            except ProviderError as exc:
                errors.append(f"{label}: {exc}")
            except Exception as exc:  # malformed payloads etc. must never crash the app
                errors.append(f"{label}: unexpected {type(exc).__name__}: {exc}")

        if not spec.sentinel_symbol:
            errors.insert(0, f"{spec.name} is not covered by Metal Sentinel")
        reason = "Live unavailable: " + " | ".join(errors)

        # CACHED: last good pull from any provider's store
        for provider in _providers_for(spec):
            stored, meta = read_store(provider, spec.key)
            if stored is None:
                continue
            series = _to_business_days(stored)
            series = series[series.index >= pd.Timestamp(start)]
            if len(series) >= config.MIN_CONTEXT_POINTS:
                return _result(spec, series, STATUS_CACHED,
                               f"{PROVIDER_LABELS[provider]}, stored copy of last good pull", reason,
                               meta.get("last_success", now), provider, meta.get("symbol"), now)
    except Exception as exc:
        errors.append(f"unexpected {type(exc).__name__}: {exc}")
        reason = "Live unavailable: " + " | ".join(errors)

    # Backup: real anchor prices with interpolated days (never written to the daily store)
    if spec.sentinel_symbol and config.sentinel_settings()["api_key"]:
        try:
            return _anchor_result(spec, start, reason, now)
        except Exception as exc:
            msg = str(exc) if isinstance(exc, ProviderError) else f"{type(exc).__name__}: {exc}"
            reason += f" | historical-points backup: {msg}"

    series = _reference_series(spec, start, end)
    return _result(spec, series, STATUS_REFERENCE, "Synthetic reference (not market data)",
                   reason, now, None, None, now)


def _live_possible(spec: MetalSpec) -> bool:
    st_ = price_source_status_light()
    return bool((spec.sentinel_symbol and st_["sentinel"]) or st_["metals_api"])


def price_source_status_light() -> dict[str, bool]:
    return {"sentinel": bool(config.sentinel_settings()["api_key"]),
            "metals_api": bool(config.metals_api_settings()["api_key"])}


def fetch_history(metal_key: str, lookback_days: int, refresh_nonce: int) -> dict[str, Any]:
    """Historical + latest price series for one metal, in its native unit.

    Never raises. Returns a dict with: series (business-day DatetimeIndex),
    status, source, message, as_of, last_obs_date, fetched_at, unit, provider, symbol.
    `refresh_nonce` only exists to bust the cache from the Refresh button.

    LIVE results are cached for CACHE_TTL_SECONDS. CACHED/REFERENCE results are
    retried after DEGRADED_RETRY_SECONDS (if a provider is configured), so a
    transient 429 does not pin a metal to stale data for a full hour.
    """
    result = _fetch_history_cached(metal_key, lookback_days, refresh_nonce)
    if result["status"] != STATUS_LIVE and _live_possible(config.METALS[metal_key]):
        age = (_utcnow() - datetime.fromisoformat(result["fetched_at"])).total_seconds()
        if age > config.DEGRADED_RETRY_SECONDS:
            _fetch_history_cached.clear(metal_key, lookback_days, refresh_nonce)
            result = _fetch_history_cached(metal_key, lookback_days, refresh_nonce)
    return result


def backfill_estimate(metal_key: str, lookback_days: int) -> int:
    """Requests a first Metal Sentinel download would cost (0 if already stored/not applicable)."""
    spec = config.METALS[metal_key]
    if not spec.sentinel_symbol or not config.sentinel_settings()["api_key"]:
        return 0
    stored, _ = read_store(PROVIDER_SENTINEL, metal_key)
    if stored is not None and len(stored) >= config.MIN_CONTEXT_POINTS:
        return 0
    return math.ceil(lookback_days / config.SENTINEL_WINDOW_DAYS)


def load_all(metal_keys: list[str], lookback_days: int, refresh_nonce: int) -> dict[str, dict]:
    """Fetch every metal independently; one failure never blocks the others."""
    return {key: fetch_history(key, lookback_days, refresh_nonce) for key in metal_keys}


def clear_price_cache() -> None:
    """Drop the in-memory cache. The on-disk store is kept, so a refresh only pulls new days."""
    _fetch_history_cached.clear()


def price_source_status() -> dict[str, Any]:
    """Configuration + quota snapshot for the sidebar (never includes the key itself)."""
    info = config.secret_info("METAL_SENTINEL_API_KEY")
    configured = bool(config.sentinel_settings()["api_key"])
    return {
        "sentinel_configured": configured,
        "sentinel_key_source": info["source"],
        "sentinel_problem": None if configured else config.describe_missing_secret("METAL_SENTINEL_API_KEY"),
        "env_file": config.ENV_FILE_STATUS,
        "metals_api_configured": bool(config.metals_api_settings()["api_key"]),
        "sentinel_budget": get_sentinel_budget().usage(),
    }


# --------------------------------------------------------------------------- #
# Macro covariates from FRED (daily). Real data only: a series that cannot be
# fetched and has no stored copy is reported MISSING and simply not used.
# --------------------------------------------------------------------------- #
def _macro_path(spec: config.MacroSpec) -> Path:
    return Path(config.DISK_CACHE_DIR) / "macro" / f"{spec.fred_id}.csv"


def _parse_fred_csv(text: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text))
    if df.shape[1] < 2:
        raise ProviderError("unexpected FRED CSV layout")
    dates = pd.to_datetime(df.iloc[:, 0], errors="coerce")          # 'DATE' or 'observation_date'
    values = pd.to_numeric(df.iloc[:, 1], errors="coerce")          # '.' marks missing -> NaN
    s = pd.Series(values.to_numpy(), index=dates).dropna()
    s = s[s.index.notna()]
    return s[~s.index.duplicated(keep="last")].sort_index().astype(float)


class FredUnreachable(ProviderError):
    """Network-level failure: no point trying the remaining series this run."""


def _fetch_fred(spec: config.MacroSpec, start: date) -> pd.Series:
    fs = config.fred_settings()
    # Plain session: no retry adapter (fail fast if FRED is unreachable) and NO custom
    # User-Agent; FRED stalls requests with unrecognised agents until they time out.
    session = requests.Session()
    timeout = (config.FRED_CONNECT_TIMEOUT, config.FRED_READ_TIMEOUT)
    try:
        if fs["api_key"]:
            resp = session.get(fs["api_url"], timeout=timeout, params={
                "series_id": spec.fred_id, "api_key": fs["api_key"], "file_type": "json",
                "observation_start": start.isoformat()})
        else:
            resp = session.get(fs["csv_url"], timeout=timeout,
                               params={"id": spec.fred_id, "cosd": start.isoformat()})
    except (requests.ConnectionError, requests.Timeout) as exc:
        raise FredUnreachable(f"cannot reach FRED ({type(exc).__name__}); check internet/proxy access "
                              "to fred.stlouisfed.org") from exc
    except requests.RequestException as exc:
        raise ProviderError(f"network error reaching FRED ({type(exc).__name__})") from exc
    if resp.status_code in (403, 407):
        raise FredUnreachable(f"FRED refused the request (HTTP {resp.status_code}); usually a corporate "
                              "proxy or firewall blocking fred.stlouisfed.org")
    if resp.status_code >= 500:
        raise ProviderError(f"FRED server error (HTTP {resp.status_code})")
    if resp.status_code == 429:
        raise ProviderError("FRED rate limit (HTTP 429)")
    if resp.status_code >= 400:
        raise ProviderError(f"FRED HTTP {resp.status_code}")
    if fs["api_key"]:
        try:
            obs = resp.json().get("observations", [])
        except ValueError as exc:
            raise ProviderError("FRED API returned non-JSON") from exc
        s = pd.Series({pd.Timestamp(o["date"]): pd.to_numeric(o.get("value"), errors="coerce") for o in obs},
                      dtype=float).dropna().sort_index()
    else:
        if "<html" in resp.text[:200].lower():
            raise ProviderError("FRED returned an HTML page instead of CSV (blocked by a proxy?)")
        s = _parse_fred_csv(resp.text)
    s = s[s.index >= pd.Timestamp(start)]
    if len(s) < 20:
        raise ProviderError(f"FRED returned only {len(s)} observations")
    return s


@st.cache_data(ttl=config.MACRO_TTL_SECONDS, show_spinner=False)
def fetch_macro(lookback_days: int, refresh_nonce: int) -> dict[str, dict[str, Any]]:
    """All configured macro series, business-day aligned, raw units. Never raises.

    Per series: status LIVE (fetched now) / CACHED (stored copy) / MISSING (unused),
    with the exact reason in `message`.
    """
    fs = config.fred_settings()
    start = date.today() - timedelta(days=lookback_days + 30)
    now = _iso(_utcnow())
    out: dict[str, dict[str, Any]] = {}
    unreachable: Optional[str] = None      # set after the first network-level failure
    for key, spec in config.MACRO_SERIES.items():
        base = {"key": key, "fred_id": spec.fred_id, "name": spec.name, "transform": spec.transform,
                "why": spec.why, "fetched_at": now}
        if not fs["enabled"]:
            out[key] = {**base, "series": None, "status": STATUS_MISSING, "source": "disabled",
                        "message": "macro covariates disabled (MACRO_COVARIATES=false)",
                        "as_of": None, "last_obs_date": None}
            continue
        path = _macro_path(spec)
        try:
            if unreachable:
                raise ProviderError(f"skipped: {unreachable}")
            raw = _fetch_fred(spec, start)
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                raw.rename("value").to_csv(path, index_label="date")
            except OSError:
                pass
            series = _to_business_days(raw.where(raw > 0) if spec.transform == "log" else raw)
            out[key] = {**base, "series": series, "status": STATUS_LIVE,
                        "source": "FRED API" if fs["api_key"] else "FRED CSV export",
                        "message": "Live pull OK", "as_of": now,
                        "last_obs_date": raw.index[-1].date().isoformat()}
        except Exception as exc:
            if isinstance(exc, FredUnreachable):
                unreachable = str(exc)
            reason = str(exc) if isinstance(exc, ProviderError) else f"{type(exc).__name__}: {exc}"
            stored = None
            if path.exists():
                try:
                    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
                    stored = df["value"].astype(float).dropna().sort_index()
                except Exception:
                    stored = None
            if stored is not None and len(stored) >= 20:
                mtime = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
                series = _to_business_days(stored.where(stored > 0) if spec.transform == "log" else stored)
                out[key] = {**base, "series": series, "status": STATUS_CACHED,
                            "source": "stored copy of last FRED pull",
                            "message": f"Live unavailable: {reason}", "as_of": _iso(mtime),
                            "last_obs_date": stored.index[-1].date().isoformat()}
            else:
                out[key] = {**base, "series": None, "status": STATUS_MISSING, "source": "none",
                            "message": f"Not used: {reason}; no stored copy yet",
                            "as_of": None, "last_obs_date": None}
    return out


def clear_macro_cache() -> None:
    fetch_macro.clear()


def macro_summary(macro: dict[str, dict[str, Any]]) -> dict[str, int]:
    counts = {STATUS_LIVE: 0, STATUS_CACHED: 0, STATUS_MISSING: 0}
    for m in macro.values():
        counts[m["status"]] = counts.get(m["status"], 0) + 1
    return counts


# --------------------------------------------------------------------------- #
# Display transforms + provenance
# --------------------------------------------------------------------------- #
def display_unit(spec: MetalSpec, mode: str) -> str:
    if mode == DisplayMode.INDEXED:
        return "Index (forecast start = 100)"
    if mode == DisplayMode.USD_KG:
        return Unit.USD_KG
    return spec.native_unit


def to_display(values, spec: MetalSpec, mode: str, base_value: float):
    """Transform native-unit prices to the chosen display mode."""
    arr = np.asarray(values, dtype=float)
    if mode == DisplayMode.INDEXED:
        return arr / base_value * 100.0
    if mode == DisplayMode.USD_KG:
        return convert_unit(arr, spec.native_unit, Unit.USD_KG)
    return arr


_PROVENANCE_KEYS = ("status", "source", "message", "as_of", "last_obs_date", "unit", "provider", "symbol",
                    "anchors", "interpolated_share")


def provenance_snapshot(results: dict[str, dict]) -> dict[str, Any]:
    """Compact, JSON-serializable provenance block for UI and exports."""
    return {key: {k: r.get(k) for k in _PROVENANCE_KEYS} for key, r in results.items()}


def provenance_json(results: dict[str, dict]) -> str:
    return json.dumps(provenance_snapshot(results), indent=2)
