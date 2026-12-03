"""Diagnose the whole pipeline outside Streamlit.

Run from the app folder:
    python check_timestral.py            # full check (1 Metal Sentinel request, 1 FRED request)
    python check_timestral.py --offline  # skip the two network checks

Prints, step by step: .env / key status, a live Metal Sentinel test call, a FRED
test download, package versions, model loading (exact error + traceback if it
fails), a synthetic forecast with covariates, and a forecast for every metal
already stored in .data_cache, including which covariates were used and why a
P50 looks flat. Exit code 0 = Timestral ran, 1 = the app would not use it.
"""
from __future__ import annotations

import logging
import platform
import sys
import warnings

logging.getLogger("streamlit").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

import config  # noqa: E402
import data_fetcher as dfm  # noqa: E402
import forecaster as fx  # noqa: E402


def line(title: str) -> None:
    print(f"\n== {title} " + "=" * max(0, 60 - len(title)))


def check_data(offline: bool) -> None:
    line(".env and keys")
    env = config.ENV_FILE_STATUS
    print(f".env path           {env['path']}")
    print(f".env exists/loaded  {env['exists']} / {env['loaded']}   python-dotenv installed: {env['dotenv_installed']}")
    if env.get("warning"):
        print("WARNING            ", env["warning"])
    for name in ("METAL_SENTINEL_API_KEY", "METALS_API_KEY", "FRED_API_KEY", "HF_TOKEN"):
        info = config.secret_info(name)
        state = ("placeholder value!" if info["placeholder"] else "set") if info["present"] else "not set"
        print(f"{name:20s} {state:20s} source: {info['source']}")
    if not config.sentinel_settings()["api_key"]:
        print("-> " + config.describe_missing_secret("METAL_SENTINEL_API_KEY"))

    if offline:
        return
    line("Metal Sentinel test call (1 request)")
    if config.sentinel_settings()["api_key"]:
        try:
            rows = dfm._rows(dfm._sentinel_get(config.sentinel_settings()["quote_path"], {"symbol": "AU", "currency": "USD"}))
            r = rows[0] if rows else {}
            print(f"OK: AU {r.get('mid') or r.get('close')} USD per {r.get('unit')} (fields: {sorted(r)[:8]}...)")
        except Exception as exc:
            print(f"FAILED: {type(exc).__name__}: {exc}")
    else:
        print("skipped: no usable key")

    line("FRED test download (1 request)")
    try:
        spec = config.MACRO_SERIES["usd_broad"]
        from datetime import date, timedelta
        s = dfm._fetch_fred(spec, date.today() - timedelta(days=60))
        print(f"OK: {spec.fred_id} {len(s)} observations, last {s.index[-1].date()} = {s.iloc[-1]:.2f}")
    except Exception as exc:
        print(f"FAILED: {type(exc).__name__}: {exc}  (macro covariates will use stored copies or be skipped)")


def main() -> int:
    check_data(offline="--offline" in sys.argv)
    line("Environment")
    print("python      ", sys.version.split()[0], platform.platform())
    for mod in ("torch", "timestral", "numpy", "pandas", "streamlit"):
        try:
            m = __import__(mod)
            print(f"{mod:12s}", getattr(m, "__version__", "installed"))
        except Exception as exc:
            print(f"{mod:12s} NOT IMPORTABLE -> {type(exc).__name__}: {exc}")

    line("Settings (config.timestral_settings)")
    settings = config.timestral_settings()
    print({k: ("***" if k == "hf_token" and v else v) for k, v in settings.items()})

    line("Load model")
    client = fx.TimestralLocalModel(settings)
    client.load()
    for k, v in client.status().items():
        print(f"{k:22s} {v}")
    if not client.available:
        print("\nFULL TRACEBACK:\n" + (client.error_traceback or "(none)"))
        print("\nRESULT: Timestral is NOT running -> the app uses the flat random-walk baseline.")
        return 1

    line("Synthetic forecast with covariates")
    rng = np.random.default_rng(0)
    t, h = 512, config.FORECAST_HORIZON
    target = np.log(1000 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, t))))
    dates = fx.context_dates(None, t)
    num, num_names, cat, cat_names = fx.calendar_covariates(dates, h)
    peers = np.vstack([target + rng.normal(0, 0.02, t), np.cumsum(rng.normal(0, 0.01, t))])
    cond = fx.Conditioning(past=peers, known=num, known_cat=cat, past_names=["peer_a", "peer_b"],
                           known_names=num_names, known_cat_names=cat_names)
    print("target  ", (1, 1, t), "past", (1, *peers.shape), "known", (1, *num.shape), "cat", (1, *cat.shape))
    try:
        out = client.predict(target, h, config.QUANTILES, cond)
    except Exception as exc:
        print("INFERENCE FAILED:", type(exc).__name__, exc)
        print("RESULT: model loads but inference fails -> the app falls back to the baseline.")
        return 1
    p50 = np.exp(out[0.5])
    print(f"P50 day1 {p50[0]:.2f} -> day{h} {p50[-1]:.2f} ({(p50[-1] / np.exp(target[-1]) - 1) * 100:+.2f}%)")
    print("quantiles returned:", [config.quantile_label(q) for q in out])

    line("Forecasts for stored metals (same path as the app)")
    engine = fx.ForecastEngine.__new__(fx.ForecastEngine)   # reuse the loaded client
    engine.client, engine.baseline = client, fx.BaselineQuantileForecaster()
    any_stored = False
    for key in config.METALS:
        s = fx._stored_series(key)
        if s is None or len(s) < config.MIN_CONTEXT_POINTS:
            continue
        any_stored = True
        s = s.asfreq(config.FORECAST_FREQ).ffill().dropna()
        values = s.to_numpy(dtype=float)[-config.CONTEXT_LENGTH:]
        dates_ctx = fx.context_dates(s.index[-1].date().isoformat(), len(values))
        c = fx.build_conditioning(dates_ctx, h, fx.peer_frame(key, dates_ctx), fx.macro_frame(dates_ctx))
        paths, eng, note = engine.predict(values, h, config.QUANTILES, c)
        lbl = {config.quantile_label(q): paths[q].tolist() for q in config.QUANTILES}
        d = fx.forecast_diagnostics(values, lbl, eng, note, c, client)
        o = d["output"]
        print(f"{key:9s} engine={eng:20s} P50 {o['p50_change_pct']:+6.2f}%  range {o['p50_range_pct']:.3f}%  "
              f"band {o['p10_p90_width_pct_end']:.1f}%  peers={len(c.peer_names)} macro={len(c.macro_names)}  flat={o['flat_p50']}")
        for r in d["flatness_reasons"]:
            print("          -", r)
    if not any_stored:
        print("No stored price history yet (.data_cache is empty). Open a metal in the app once, then rerun.")

    print("\nRESULT: Timestral-28M runs locally. If the app still shows the baseline, restart "
          "`streamlit run app.py` or press 'Retry loading model' in the sidebar.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
