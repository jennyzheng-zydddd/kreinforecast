"""Daily metal prices from Metal Sentinel (via RapidAPI), as business-day series."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone

import numpy as np
import requests

RAPIDAPI_HOST = "metal-sentinel.p.rapidapi.com"
DAYS_PER_CALL = 30   # /metal-history returns at most 30 daily points per request
MIN_POINTS = 60      # below this the model has too little context to forecast


@dataclass(frozen=True)
class Metal:
    name: str
    symbol: str   # Metal Sentinel symbol
    unit: str


# Base metals (NI, AL, PB, ZN, CU) are left out on purpose: as of 2026-11-27 their /metal-history
# fails on Metal Sentinel's side ('relation "cagg_hades_base_metal_1d" does not exist').
METALS: dict[str, Metal] = {
    "gold":     Metal("Gold",     "AU", "USD/troy oz"),
    "platinum": Metal("Platinum", "PT", "USD/troy oz"),
    "rhodium":  Metal("Rhodium",  "RH", "USD/troy oz"),
}


class PriceAPIError(RuntimeError):
    pass


def _unix(d: date) -> int:
    return int(datetime.combine(d, time(), tzinfo=timezone.utc).timestamp())


def _window(symbol: str, start: date, end: date) -> dict[date, float]:
    """Daily mid prices (average of ask and bid) for one window of at most DAYS_PER_CALL days."""
    base_url = os.environ.get("METAL_SENTINEL_BASE_URL", f"https://{RAPIDAPI_HOST}").rstrip("/")
    try:
        resp = requests.get(
            f"{base_url}/metal-history",
            headers={"x-rapidapi-key": os.environ["METAL_SENTINEL_API_KEY"], "x-rapidapi-host": RAPIDAPI_HOST},
            params={"symbol": symbol, "currency": "USD", "startTime": _unix(start), "endTime": _unix(end),
                    "limit": DAYS_PER_CALL},
            timeout=30,
        )
        payload = resp.json()
    except requests.RequestException as exc:
        raise PriceAPIError(f"Metal Sentinel request failed: {type(exc).__name__}") from exc
    except ValueError as exc:
        raise PriceAPIError(f"Metal Sentinel {resp.status_code}: non-JSON response") from exc
    # Validation and upstream errors come back as HTTP 200 with an "error" field; RapidAPI errors use "message".
    if resp.status_code >= 400 or not isinstance(payload, dict) or "error" in payload:
        detail = payload.get("error") or payload.get("message") if isinstance(payload, dict) else payload
        raise PriceAPIError(f"Metal Sentinel {resp.status_code}: {detail}")

    points: dict[date, float] = {}
    for row in payload.get("results") or []:
        ask, bid = float(row.get("ask") or 0), float(row.get("bid") or 0)
        price = (ask + bid) / 2 if ask > 0 and bid > 0 else max(ask, bid)
        if price > 0 and np.isfinite(price):
            points[datetime.fromtimestamp(row["timestamp"], timezone.utc).date()] = price
    return points


def _drop_spikes(points: dict[date, float], half_window: int = 5, max_dev: float = 0.20) -> dict[date, float]:
    """Drop bad prints: prices more than `max_dev` away from the median of the surrounding days.

    Dealer quotes on market holidays (Christmas, New Year, Good Friday) are sometimes broken,
    e.g. rhodium dropping 50% for one day and jumping back.
    """
    days = sorted(points)
    values = np.array([points[d] for d in days])
    keep = {}
    for i, d in enumerate(days):
        local = np.median(values[max(0, i - half_window): i + half_window + 1])
        if abs(values[i] / local - 1) <= max_dev:
            keep[d] = points[d]
    return keep


def fetch_history(metal: Metal, today: date) -> tuple[np.ndarray, np.ndarray]:
    """Return (business-day dates, daily prices) up to yesterday; today's quote is still moving."""
    if not os.environ.get("METAL_SENTINEL_API_KEY"):
        raise PriceAPIError("METAL_SENTINEL_API_KEY is not set")
    history_days = int(os.environ.get("METAL_SENTINEL_HISTORY_DAYS", "1826"))  # 5 years: seasonality needs several cycles

    last_day = today - timedelta(days=1)
    first_day = today - timedelta(days=history_days)
    windows = []
    start = first_day
    while start <= last_day:
        end = min(start + timedelta(days=DAYS_PER_CALL - 1), last_day)
        windows.append((start, end))
        start = end + timedelta(days=1)

    points: dict[date, float] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:  # ~61 calls per metal for 5 years
        for chunk in pool.map(lambda w: _window(metal.symbol, *w), windows):
            points.update(chunk)
    points = _drop_spikes({d: p for d, p in points.items() if first_day <= d <= last_day})
    if len(points) < MIN_POINTS:
        raise PriceAPIError(f"Metal Sentinel returned only {len(points)} daily prices for {metal.symbol}")

    # Business-day grid from first to last price; weekend quotes are dropped, holidays carry forward.
    days = np.arange(min(points), max(points) + timedelta(days=1), dtype="datetime64[D]")
    days = days[np.is_busday(days)]
    prices = np.empty(len(days))
    last = np.nan
    for i, d in enumerate(days):
        last = points.get(d.item(), last)
        prices[i] = last
    keep = ~np.isnan(prices)
    return days[keep], prices[keep]
