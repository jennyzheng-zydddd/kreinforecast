"""HTTP API: one GET that returns prices + Timestral forecast for every metal.

Prices and forecasts are computed on the first request of each UTC day, then served from memory.
"""
from __future__ import annotations

import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

import forecast
import prices

HORIZONS = (30, 60)
FAILURE_RETRY_SECONDS = 900  # after a price API error, wait before asking again for that metal


@asynccontextmanager
async def lifespan(_: FastAPI):
    forecast.load_model()  # load weights at startup, not on the first request
    yield


app = FastAPI(title="nordlys-forecast", lifespan=lifespan)
if origins := [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]:
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["GET"])

_lock = threading.Lock()
_history: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}   # (metal, day) -> (dates, prices)
_forecasts: dict[tuple[str, str, int], dict] = {}                     # (metal, day, horizon) -> result
_failures: dict[str, tuple[float, str]] = {}                          # metal -> (time, error)


def _daily_forecast(key: str, horizon: int) -> dict:
    """Forecast for one metal, computed at most once per UTC day. Raises PriceAPIError."""
    today = datetime.now(timezone.utc).date()
    day = today.isoformat()
    if (cached := _forecasts.get((key, day, horizon))) is not None:
        return cached
    with _lock:
        if (cached := _forecasts.get((key, day, horizon))) is not None:
            return cached
        if (key, day) not in _history:
            if (failed := _failures.get(key)) and time.monotonic() - failed[0] < FAILURE_RETRY_SECONDS:
                raise prices.PriceAPIError(failed[1])
            try:
                _history[(key, day)] = prices.fetch_history(prices.METALS[key], today)
            except prices.PriceAPIError as exc:
                _failures[key] = (time.monotonic(), str(exc))
                raise
            _failures.pop(key, None)
        dates, values = _history[(key, day)]
        future = np.busday_offset(dates[-1], np.arange(1, horizon + 1), roll="forward")
        paths = forecast.predict(dates, values, future)
        metal = prices.METALS[key]
        result = {
            "metal": key,
            "name": metal.name,
            "unit": metal.unit,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "last_observation": {"date": str(dates[-1]), "price": round(float(values[-1]), 4)},
            "history": [{"date": str(d), "price": round(float(v), 4)} for d, v in zip(dates, values)],
            "forecast": [
                {"date": str(d), **{f"p{round(q * 100)}": round(float(paths[q][i]), 4) for q in forecast.QUANTILES}}
                for i, d in enumerate(future)
            ],
        }
        # Keep only today's entries so memory does not grow day after day.
        for store in (_history, _forecasts):
            for k in [k for k in store if k[1] != day]:
                del store[k]
        _forecasts[(key, day, horizon)] = result
        return result


@app.get("/forecast")
def get_forecast(
    horizon: int = Query(30, description="Forecast length in business days: 30 or 60"),
    history_days: int = Query(120, ge=0, le=600, description="Business days of past prices to include"),
    metals: str | None = Query(None, description="Comma-separated metal keys; default: all"),
) -> dict:
    if horizon not in HORIZONS:
        raise HTTPException(422, f"horizon must be one of {HORIZONS}")
    keys = [m.strip() for m in metals.split(",") if m.strip()] if metals else list(prices.METALS)
    if unknown := [k for k in keys if k not in prices.METALS]:
        raise HTTPException(422, f"Unknown metals {unknown}. Available: {list(prices.METALS)}")

    results, errors = [], {}
    for key in keys:
        try:
            r = _daily_forecast(key, horizon)
        except prices.PriceAPIError as exc:
            errors[key] = str(exc)
            continue
        results.append({**r, "history": r["history"][-history_days:] if history_days else []})
    if not results:
        raise HTTPException(502, {"errors": errors})
    return {"model": forecast.MODEL_NAME, "horizon": horizon, "metals": results, "errors": errors}


if __name__ == "__main__":  # local dev server: `uv run src/api.py`
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8080")))
