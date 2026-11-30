# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A minimal FastAPI backend, deployed on Cloud Run and consumed by a separate web-app frontend. It serves 30- or 60-business-day quantile forecasts (P10/P25/P50/P75/P90) of metal prices. Prices are daily quotes from Metal Sentinel through RapidAPI (`metal-sentinel.p.rapidapi.com`, Kitco spot data). Earlier versions used Metals-API by mistake, then MetalCharts, whose Free tier only allowed 30 days of history. Forecasts come from Timestral-28M (Mistral's open-weight time-series model), which runs in-process on CPU. There is no external model service and no model API key. The old Streamlit prototype has been removed and lives only in git history.

## Commands

```bash
uv sync                                            # torch comes from the PyTorch CPU index (see [tool.uv.sources])
uv run --env-file .env src/api.py                  # dev server on :8080, OpenAPI docs at /docs; .env holds the key
uv lock                                            # after changing dependencies; the Dockerfile uses --frozen
```

There is no test suite and no linter config. Without a real key, run the server against a mock: point `METAL_SENTINEL_BASE_URL` at a local server that imitates `/metal-history`. A mock never says anything about forecast quality: a random-walk mock produces flat forecasts by construction. Docker is not installed locally. Cloud Run builds the image remotely with `gcloud run deploy --source .` (the full command is in README.md).

## Architecture

Three plain scripts in `src/`, imported as top-level modules (`uvicorn --app-dir src api:app`; `package = false`, no build step):

- **`prices.py`** holds the `METALS` table and the Metal Sentinel client.
  - There are 3 metals: AU, PT and RH, all in USD/troy oz. Base metals (NI, AL, PB, ZN, CU) are excluded because their `/metal-history` fails on the provider side with an SQL error (checked 2026-11-27). Tin is not offered.
  - RapidAPI paths have no `/api` prefix (`/metal-history`), even though the official OpenAPI spec says `/api/metal-history`. Requests send the `x-rapidapi-key` and `x-rapidapi-host` headers.
  - `/metal-history?symbol&currency&startTime&endTime&limit=30` takes Unix seconds and returns at most 30 calendar-day points per call, newest first, weekends included.
  - `METAL_SENTINEL_HISTORY_DAYS` (default 1826, i.e. 5 years, needed for seasonality) is split into 30-day windows, about 61 calls per metal, fetched with an 8-thread pool. Do not widen the window or drop `limit=30`: without it the API returns only 10 points.
  - In the history, `close`, `open` and `mid` are always 0. The daily price is therefore `(ask + bid) / 2`.
  - `_drop_spikes` removes prints more than 20% from an 11-day rolling median. Rhodium dealer quotes break on holidays (for example −50% on 24 Dec, then back on 26 Dec).
  - Days up to yesterday are projected onto a numpy business-day grid, with forward fill. `MIN_POINTS` is 60.
  - Provider errors come back as HTTP 200 with an `error` field and surface as `PriceAPIError`.
- **`forecast.py`** holds the Timestral wrapper.
  - The model is loaded once per process from `MODEL_PATH`, which is either a local directory or a Hugging Face repo id.
  - The model natively returns 21 quantile levels. `QUANTILES` picks the subset that is exposed.
  - `predict(dates, prices, future)` adds an explicit overlay on top of Timestral: a damped trend (`TREND_WINDOW` 120, `TREND_DAMPING` 0.95) and a monthly seasonal profile (`SEASON_WEIGHT` 0.5, skipped below `MIN_SEASON_DAYS`).
    - The user explicitly wants visible trend and seasonality. Timestral alone, on price-only data, produces near-flat medians.
    - The overlay multiplies every quantile by the same factor, so band widths stay Timestral's.
    - The settings come from a rolling backtest on 5 years of the 3 metals. Pinball loss was +0.8% at 30 days and -1.1% at 60 days versus Timestral alone.
    - Stronger settings (undamped trend, weight 1.0) were 6–30% worse. Re-run a backtest before changing them.
  - `symmetric_averaging=False` is set on purpose, at the user's request. The library default averages the forecast with the mirrored forecast of `-prices`, which smooths the trajectory into a near-flat line. With it off, the P50 path follows the model's own direction (about 2–3× more movement) at essentially the same backtest accuracy, and inference needs one pass instead of two.
- **`api.py`** holds the FastAPI app, which has a single endpoint, `GET /forecast?horizon=30|60&history_days=&metals=`. It returns every requested metal's history and forecast in one response, because the frontend calls it directly. Keep it to one endpoint unless asked otherwise.
  - The model loads at startup through `lifespan`.
  - Results are cached in memory, keyed by `(metal, UTC day[, horizon])`. A double-checked global lock means each metal is fetched and forecast once per day per instance. Entries from previous days are evicted on the next computation.
  - "Daily updates" therefore means recomputing on the first request of each UTC day. There is no scheduler.
  - A metal whose Metal Sentinel fetch fails is listed under `errors` while the rest still return HTTP 200. The failure is cached for `FAILURE_RETRY_SECONDS` so each request does not burn quota. HTTP 502 is returned only when every requested metal fails.
  - CORS is enabled only when `ALLOWED_ORIGINS` is set.

The Dockerfile bakes the Timestral-28M weights (about 111 MB) into the image and sets `HF_HUB_OFFLINE=1`, so cold starts never hit Hugging Face. Peak memory is about 520 MB, so 1 GiB is enough on Cloud Run.

The key is on the RapidAPI Free plan: 7,500 requests per month, with remaining quota in the `X-RateLimit-Requests-Remaining` header. A full refresh costs about 183 requests and takes about 25 s, which allows about 40 refreshes per month. Every cold start pays it again, so deploy with `--min-instances 1 --max-instances 1`.
