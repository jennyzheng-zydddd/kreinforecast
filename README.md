# nordlys-forecast

An HTTP backend that forecasts metal prices with Timestral-28M (Mistral), running locally on CPU.
Daily prices come from [Metal Sentinel](https://metal-sentinel.com) through RapidAPI (source: Kitco spot quotes).
Forecasts are regenerated automatically every day (UTC).

## Project layout

```
src/
  api.py        FastAPI app: the single GET /forecast endpoint and the in-memory daily cache
  forecast.py   Timestral-28M wrapper, plus the trend and seasonality overlay
  prices.py     Metal list and Metal Sentinel client (history download, spike cleaning)
pyproject.toml  Dependencies (managed with uv)
uv.lock         Locked dependency versions
```

## API

There is a single endpoint: `GET /forecast`. It returns past prices and the Timestral forecast for every metal.

| Parameter | Default | |
|---|---|---|
| `horizon` | `30` | `30` or `60` business days (metals are not quoted on weekends) |
| `history_days` | `120` | business days of past prices to include (0–600) |
| `metals` | all | optional filter, e.g. `metals=gold,rhodium` |

Metals: `gold`, `platinum`, `rhodium` (USD/troy oz).

```json
{
  "model": "timestral-28m",
  "horizon": 30,
  "metals": [
    {
      "metal": "gold", "name": "Gold", "unit": "USD/troy oz",
      "generated_at": "2026-11-27T09:00:00+00:00",
      "last_observation": {"date": "2026-11-26", "price": 3571.7},
      "history":  [{"date": "2026-06-10", "price": 3402.5}, ...],
      "forecast": [{"date": "2026-11-27", "p10": 3480.1, "p25": 3530.4, "p50": 3585.8, "p75": 3640.3, "p90": 3690.9}, ...]
    }
  ],
  "errors": {}
}
```

The daily price is the average of Metal Sentinel's `ask` and `bid` (the `close`/`mid` fields of the history are
always empty), up to yesterday: the current day is excluded. Obviously wrong quotes (more than 20% away from the
median of the surrounding days, typical of rhodium on public holidays) are dropped and replaced with the previous price.

If one metal fails, it is listed under `errors` and the others are still returned (HTTP 200). That metal is not
requested from the API again for 15 minutes. Invalid parameters return `422`; `502` is returned only when every
requested metal fails.

The first request of the day downloads the prices and computes the forecasts (~25 s). Later requests are served
from the in-memory cache.

## Model

The bands (P10–P90) are Timestral-28M's, computed on 5 years of history. Two components estimated from the data
are added to the trajectory and applied to every quantile:

- **trend**: the slope of the last 120 business days, damped (φ = 0.95) so it does not continue forever;
- **seasonality**: the average return of each calendar month across the years of history, at 50% weight (the profile is noisy).

These settings come from a backtest on gold, platinum and rhodium (about 140 forecasts per horizon, last 2 years).
Compared with Timestral alone, the error is +0.8% at 30 days and −1.1% at 60 days, with roughly twice as much
movement in the curve. A full trend or 100% seasonality made the error 6% to 30% worse. The components can be tuned
in `src/forecast.py`; run a new backtest before changing them.

## Metal Sentinel

- `/metal-history` returns at most 30 days per call: 5 years of history is ~61 calls per metal, ~183 for the
  3 metals, run in parallel.
- Free plan: 7,500 requests/month. The history goes back at least 5 years.
- On RapidAPI the paths do not have the `/api` prefix shown in the official docs (`/metal-history`, not `/api/metal-history`).
- Nickel, aluminium, lead, zinc and copper are excluded: as of 27 Nov 2026 their history returns a provider-side error
  (`relation "cagg_hades_base_metal_1d" does not exist`). Tin is not available.

## Configuration (environment variables)

| Variable | Default | |
|---|---|---|
| `METAL_SENTINEL_API_KEY` | — | required (RapidAPI key) |
| `METAL_SENTINEL_HISTORY_DAYS` | `1826` | calendar days of history (every 30 days = 1 call per metal); below ~2 years seasonality is turned off |
| `ALLOWED_ORIGINS` | empty (CORS disabled) | comma-separated frontend origins |
| `METAL_SENTINEL_BASE_URL` | `https://metal-sentinel.p.rapidapi.com` | |
| `MODEL_PATH` | `mistralai/Timestral-28M` | in the Docker image it points to the bundled weights |

## Local development

```bash
uv sync
uv run --env-file .env src/api.py    # http://localhost:8080/docs
```

`.env` (excluded from git and from the Docker image) holds `METAL_SENTINEL_API_KEY`.
Every local restart downloads the full history again (~183 requests), so avoid restarting the server needlessly.

## Deploying to Cloud Run

`./deploy.sh` does everything: the key's secret (taken from `.env` if missing), a dedicated service account, a
remote build and the deploy to the `forecast-test` service, with CORS open to the test frontend (`frontend-test`)
and to the frontend in development (`localhost:5173`). The manual steps, for another service:

```bash
printf '%s' "YOUR_KEY" | gcloud secrets create metal-sentinel-api-key --data-file=-
gcloud run deploy nordlys-forecast --source . --region europe-west1 \
  --memory 1Gi --cpu 1 --min-instances 1 --max-instances 1 \
  --set-secrets METAL_SENTINEL_API_KEY=metal-sentinel-api-key:latest \
  --set-env-vars ALLOWED_ORIGINS=https://your-webapp.com \
  --allow-unauthenticated
```

The cache lives in memory: every new instance (a cold start, or the first request of the day) downloads the history
again, i.e. ~183 requests. With 7,500 requests/month that is about 40 refreshes per month; one refresh a day uses ~30.
That is why the command uses `--min-instances 1` (an always-on instance, so no cold starts that download the history
again) and `--max-instances 1`. Without `--min-instances 1`, every cold start costs another ~183 requests.
