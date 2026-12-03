"""Local Timestral-28M forecasting, fallback baseline, backtests and chart payload.

The model (`mistralai/Timestral-28M`) is downloaded from Hugging Face once and run
in-process with the `timestral` package; there is no remote forecasting endpoint.

Each forecast is conditioned on:
    * target       log price of the selected metal                        (1, 1, T)
    * past covs    (known over the context only, so no look-ahead)          (1, C_past, T)
                   - peers: log prices of the other 6 metals
                   - macro: FRED daily series (USD index, 10Y yield, 10Y-2Y,
                     breakeven inflation, WTI, USD/CNY, VIX)
                   both read from the on-disk stores: no extra API calls here
    * known covs   calendar features over context + horizon                (1, C_known, T+H)
                   numeric: day-of-year sin/cos, position in month/quarter
                   categorical: day of week, month

Log prices are used (not returns): the model forecasts the price path directly,
so its quantiles map back to price quantiles exactly via exp(); per-step return
quantiles cannot be summed into price quantiles.

If the package or weights are unavailable, or inference fails, the metal falls
back to a zero-drift random-walk baseline and `engine_note` says why.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from statistics import NormalDist
from typing import Any, Optional

import numpy as np
import pandas as pd
import streamlit as st

import config
from config import DisplayMode, quantile_label
from data_fetcher import (
    PROVIDER_METALS_API,
    PROVIDER_SENTINEL,
    _macro_path,
    _store_paths,
    display_unit,
    read_store,
    to_display,
)

FILES_VERSION = "2026-12-02d"   # must match app.py; all four .py files ship together
ENGINE_TIMESTRAL = config.TIMESTRAL_MODEL_NAME
ENGINE_BASELINE = "baseline-random-walk"
# Bump when the engine changes: it is part of the cache key, so a running
# Streamlit server never keeps serving an engine object from an older file.
ENGINE_VERSION = "local-hf-4"
TIMESTRAL_INSTALL_HINT = ("python -m pip install -r requirements-model.txt "
                          "(needs Git; uses the same Python that runs Streamlit)")


class ForecastBackendError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# Conditioning: peer metals (past covariates) + calendar (known-future covariates)
# --------------------------------------------------------------------------- #
@dataclass
class Conditioning:
    past: Optional[np.ndarray] = None        # (C_past, T)       float, NaN = missing
    known: Optional[np.ndarray] = None       # (C_known, T + H)  float
    known_cat: Optional[np.ndarray] = None   # (C_cat, T + H)    integer codes as float
    past_names: list[str] = field(default_factory=list)
    past_groups: list[str] = field(default_factory=list)      # "peer" | "macro", parallel to past_names
    known_names: list[str] = field(default_factory=list)
    known_cat_names: list[str] = field(default_factory=list)

    def trimmed(self, t: int, horizon: int) -> "Conditioning":
        """Keep only the last `t` context steps (to match a trimmed target context)."""
        return Conditioning(
            past=None if self.past is None else self.past[:, -t:],
            known=None if self.known is None else self.known[:, -(t + horizon):],
            known_cat=None if self.known_cat is None else self.known_cat[:, -(t + horizon):],
            past_names=self.past_names, past_groups=self.past_groups, known_names=self.known_names,
            known_cat_names=self.known_cat_names,
        )

    @property
    def peer_names(self) -> list[str]:
        return [n for n, g in zip(self.past_names, self.past_groups) if g == "peer"]

    @property
    def macro_names(self) -> list[str]:
        return [n for n, g in zip(self.past_names, self.past_groups) if g == "macro"]

    def summary(self) -> dict[str, Any]:
        return {
            "peer_metals": self.peer_names,
            "macro": self.macro_names,
            "past_covariates": self.past_names,
            "known_covariates": self.known_names,
            "categorical_known_covariates": self.known_cat_names,
        }

    def describe(self) -> str:
        peers = f"{len(self.peer_names)} peer metals" if self.peer_names else "no peer metals"
        macro = (f"{len(self.macro_names)} macro series ({', '.join(self.macro_names)})"
                 if self.macro_names else "no macro series")
        return f"{peers} + {macro} + calendar covariates"


def context_dates(last_date: str | date | None, n: int) -> pd.DatetimeIndex:
    """Business-day dates of a context that ends at `last_date` (series are 'B' frequency)."""
    end = pd.Timestamp(last_date) if last_date else pd.Timestamp(date.today())
    end = end if end.dayofweek < 5 else end - pd.offsets.BDay(1)
    return pd.bdate_range(end=end.normalize(), periods=n)


def calendar_covariates(dates_ctx: pd.DatetimeIndex, horizon: int):
    """Known-future covariates over context + horizon (deterministic from the calendar)."""
    full = dates_ctx.append(pd.bdate_range(dates_ctx[-1] + pd.offsets.BDay(1), periods=horizon))
    doy = full.dayofyear.to_numpy(dtype=float)
    dim = full.days_in_month.to_numpy(dtype=float)
    q_pos = ((full.month.to_numpy() - 1) % 3) / 3.0 + (full.day.to_numpy() - 1) / (dim * 3.0)
    numeric = np.vstack([
        np.sin(2 * np.pi * doy / 365.25),
        np.cos(2 * np.pi * doy / 365.25),
        (full.day.to_numpy() - 1) / (dim - 1),       # 0 at month start -> 1 at month end
        q_pos,                                       # 0 at quarter start -> ~1 at quarter end
    ])
    categorical = np.vstack([
        full.dayofweek.to_numpy(dtype=float),        # 0..4
        (full.month.to_numpy() - 1).astype(float),   # 0..11
    ])
    return (numeric, ["doy_sin", "doy_cos", "month_position", "quarter_position"],
            categorical, ["day_of_week", "month"])


def _stored_series(metal_key: str) -> Optional[pd.Series]:
    """Last good real-market pull from disk (never synthetic reference data)."""
    for provider in (PROVIDER_SENTINEL, PROVIDER_METALS_API):
        series, _ = read_store(provider, metal_key)
        if series is not None and len(series):
            idx = pd.DatetimeIndex(series.index)
            if idx.tz is not None:
                idx = idx.tz_convert(None)
            s = pd.Series(series.to_numpy(dtype=float), index=idx.normalize())
            return s[~s.index.duplicated(keep="last")].sort_index()
    return None


def peer_frame(target_key: str, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Log prices of other metals aligned to `dates` (columns = metal keys)."""
    cols: dict[str, pd.Series] = {}
    for key in config.METALS:
        if key == target_key:
            continue
        s = _stored_series(key)
        if s is None:
            continue
        aligned = (s.reindex(s.index.union(dates)).ffill(limit=config.PEER_FFILL_LIMIT)
                   .reindex(dates))
        if aligned.notna().sum() < config.MIN_CONTEXT_POINTS:
            continue
        cols[key] = np.log(aligned.where(aligned > 0))
    if not cols:
        return pd.DataFrame(index=dates)
    frame = pd.DataFrame(cols, index=dates)
    best = frame.notna().mean().sort_values(ascending=False).index[: config.MAX_PEER_METALS]
    return frame[list(best)]


def _stored_macro(spec: config.MacroSpec) -> Optional[pd.Series]:
    path = _macro_path(spec)
    if not path.exists():
        return None
    try:
        df = pd.read_csv(path, parse_dates=["date"], index_col="date")
        s = df["value"].astype(float).dropna().sort_index()
        return s[~s.index.duplicated(keep="last")] if len(s) else None
    except Exception:
        return None


def macro_frame(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """FRED macro series (log for levels/indices, raw for rates) aligned to `dates`."""
    if not config.fred_settings()["enabled"]:
        return pd.DataFrame(index=dates)
    cols: dict[str, pd.Series] = {}
    for key, spec in config.MACRO_SERIES.items():
        s = _stored_macro(spec)
        if s is None:
            continue
        aligned = (s.reindex(s.index.union(dates)).ffill(limit=config.MACRO_FFILL_LIMIT).reindex(dates))
        if aligned.notna().mean() < config.MACRO_MIN_COVERAGE:
            continue
        cols[key] = np.log(aligned.where(aligned > 0)) if spec.transform == "log" else aligned
    return pd.DataFrame(cols, index=dates) if cols else pd.DataFrame(index=dates)


def inputs_signature() -> str:
    """Changes whenever stored peer prices or macro series change (part of the cache key)."""
    parts = []
    for key in config.METALS:
        for provider in (PROVIDER_SENTINEL, PROVIDER_METALS_API):
            p = _store_paths(provider, key)[0]
            if p.exists():
                parts.append(f"{p.name}:{int(p.stat().st_mtime)}")
    for spec in config.MACRO_SERIES.values():
        p = _macro_path(spec)
        if p.exists():
            parts.append(f"{p.name}:{int(p.stat().st_mtime)}")
    return "|".join(parts)


def build_conditioning(dates_ctx: pd.DatetimeIndex, horizon: int, peers: pd.DataFrame,
                       macro: Optional[pd.DataFrame] = None) -> Conditioning:
    num, num_names, cat, cat_names = calendar_covariates(dates_ctx, horizon)
    frames, groups = [], []
    for frame, group in ((peers, "peer"), (macro, "macro")):
        if frame is None or not len(frame.columns):
            continue
        f = frame.reindex(dates_ctx)
        f = f.loc[:, f.notna().any()]
        frames.append(f)
        groups += [group] * len(f.columns)
    past_df = pd.concat(frames, axis=1) if frames else pd.DataFrame(index=dates_ctx)
    past = past_df.to_numpy(dtype=float).T if len(past_df.columns) else None
    return Conditioning(past=past, known=num, known_cat=cat, past_names=list(past_df.columns),
                        past_groups=groups, known_names=num_names, known_cat_names=cat_names)


# --------------------------------------------------------------------------- #
# Local Timestral-28M (Hugging Face weights, in-process inference)
# --------------------------------------------------------------------------- #
def _to_numpy(x: Any) -> np.ndarray:
    if hasattr(x, "detach"):                     # torch.Tensor
        x = x.detach().float().cpu().numpy()
    return np.asarray(x, dtype=float)


def _short_exc(exc: BaseException, limit: int = 300) -> str:
    return f"{type(exc).__name__}: {str(exc)[:limit]}"


class TimestralLocalModel:
    """Loads `mistralai/Timestral-28M` once and serves quantile forecasts.

    Every attribute the UI reads (model_id, device, error, error_stage,
    error_traceback, available, status_message) exists from __init__ onward, so
    reading them can never raise, whatever failed.

    Documented `timestral` API used:
        TimestralForecaster.from_pretrained(repo_id, device=...)
        forecaster.forecast(context (B,V,T), prediction_length=H,
                            past_covariates=(B,C,T), known_covariates=(B,C,T+H),
                            categorical_known_covariates=(B,C,T+H))
        -> .quantile(q) (B,V,H), .quantiles (B,V,H,21), .quantile_levels
    """

    def __init__(self, settings: Optional[dict[str, Any]] = None):
        settings = dict(settings or {})
        self.settings = settings
        self.model_id: str = settings.get("model_id") or config.TIMESTRAL_HF_MODEL_ID
        self.requested_device: str = (settings.get("device") or "auto").lower()
        self.device: Optional[str] = None
        self.model = None
        self.error: Optional[str] = None             # human-readable reason, None when healthy
        self.error_stage: Optional[str] = None       # import | download/load | inference
        self.error_traceback: Optional[str] = None   # full traceback for the diagnostics panel
        self.last_inference_error: Optional[str] = None
        self.package_version: Optional[str] = None
        self.torch_version: Optional[str] = None
        self.load_seconds: Optional[float] = None
        self._lock = threading.Lock()                # one forward pass at a time across sessions

    # ---- status ------------------------------------------------------------
    @property
    def available(self) -> bool:
        return self.model is not None

    @property
    def status_message(self) -> str:
        if self.available:
            return f"{self.model_id} loaded locally on {self.device}"
        return f"{self.model_id} not loaded ({self.error_stage or 'unknown stage'}): {self.error}"

    def status(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id, "available": self.available,
            "requested_device": self.requested_device, "device": self.device,
            "error_stage": self.error_stage, "error": self.error,
            "last_inference_error": self.last_inference_error,
            "timestral_version": self.package_version, "torch_version": self.torch_version,
            "load_seconds": self.load_seconds,
        }

    def _fail(self, stage: str, exc: BaseException, hint: str = "") -> None:
        import traceback
        self.model = None
        self.error_stage = stage
        self.error = _short_exc(exc) + (f" -> {hint}" if hint else "")
        self.error_traceback = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))

    # ---- loading -----------------------------------------------------------
    def _resolve_device(self, torch_mod: Any) -> str:
        if self.requested_device not in ("", "auto"):
            return self.requested_device
        try:
            if torch_mod is not None and torch_mod.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        return "cpu"

    def load(self) -> None:
        import time
        # 1) import: catch everything (Windows torch DLL problems raise OSError, not ImportError)
        try:
            import torch                                   # noqa: F401
            self.torch_version = getattr(torch, "__version__", None)
        except Exception as exc:
            self._fail("import", exc, "install the model packages: python -m pip install -r requirements-model.txt")
            return
        try:
            import timestral
            from timestral import TimestralForecaster
            self.package_version = getattr(timestral, "__version__", "installed")
        except Exception as exc:
            msg = str(exc).lower()
            if isinstance(exc, OSError) and ("dll" in msg or "winerror" in msg):
                hint = ("PyTorch's DLLs failed to load: install the Microsoft Visual C++ Redistributable "
                        "(x64) and reinstall the CPU build: pip install --force-reinstall torch")
            else:
                hint = TIMESTRAL_INSTALL_HINT
            self._fail("import", exc, hint)
            return

        # 2) download / load weights
        device = self._resolve_device(torch)
        options = {
            "token": self.settings.get("hf_token"),
            "cache_dir": self.settings.get("cache_dir"),
            "local_files_only": self.settings.get("local_files_only") or None,
        }
        options = {k: v for k, v in options.items() if v}
        t0 = time.perf_counter()
        try:
            try:
                model = TimestralForecaster.from_pretrained(self.model_id, device=device, **options)
            except TypeError as exc:
                if not options:
                    raise
                # package version without some keyword options: retry without them, but say so
                self.last_inference_error = f"from_pretrained ignored options {sorted(options)}: {exc}"
                model = TimestralForecaster.from_pretrained(self.model_id, device=device)
            if hasattr(model, "eval"):
                model.eval()
        except Exception as exc:
            hint = ("check internet access to huggingface.co, or set HF_TOKEN if the repo asks you "
                    "to log in; set TIMESTRAL_DEVICE=cpu if the GPU is the problem")
            self._fail("download/load", exc, hint)
            return
        self.model, self.device = model, device
        self.error = self.error_stage = self.error_traceback = None
        self.load_seconds = round(time.perf_counter() - t0, 2)

    # ---- inference ---------------------------------------------------------
    def _extract(self, fc: Any, q: float, horizon: int) -> np.ndarray:
        try:
            arr = _to_numpy(fc.quantile(q))[0, 0, :horizon]
        except Exception:
            levels = np.asarray(fc.quantile_levels, dtype=float)
            grid = _to_numpy(fc.quantiles)[0, 0, :horizon, :]          # (H, 21)
            arr = np.array([np.interp(q, levels, row) for row in grid])
        if arr.shape[0] < horizon or not np.all(np.isfinite(arr)):
            raise ForecastBackendError(f"model returned {arr.shape[0]} steps or non-finite values for q={q}")
        return arr

    def predict(self, context: np.ndarray, horizon: int, quantiles: tuple[float, ...],
                cond: Optional[Conditioning]) -> dict[float, np.ndarray]:
        if not self.available:
            raise ForecastBackendError(self.error or "model not loaded")
        kwargs: dict[str, Any] = {}
        if cond is not None:
            if cond.past is not None and cond.past.shape[0]:
                kwargs["past_covariates"] = cond.past[None].astype(np.float32)
            if cond.known is not None:
                kwargs["known_covariates"] = cond.known[None].astype(np.float32)
            if cond.known_cat is not None:
                kwargs["categorical_known_covariates"] = cond.known_cat[None].astype(np.float32)
        ctx = np.asarray(context, dtype=np.float32)[None, None, :]        # (1, 1, T)
        _check_shapes(ctx, kwargs, horizon)
        try:
            with self._lock:
                import torch
                with torch.inference_mode():
                    fc = self.model.forecast(ctx, prediction_length=horizon, **kwargs)
            out = {q: self._extract(fc, q, horizon) for q in quantiles}
        except Exception as exc:
            self.last_inference_error = _short_exc(exc)
            raise ForecastBackendError(f"inference failed: {_short_exc(exc)}") from exc
        self.last_inference_error = None
        return out


TimestralClient = TimestralLocalModel   # backwards-compatible name


def _check_shapes(ctx: np.ndarray, kwargs: dict[str, Any], horizon: int) -> None:
    """Fail loudly (not silently) if inputs are misaligned with the target."""
    b, v, t = ctx.shape
    if t < 2 * 32:
        raise ForecastBackendError(f"context too short for the model ({t} steps)")
    if not np.all(np.isfinite(ctx)):
        raise ForecastBackendError("target context contains NaN/inf")
    if "past_covariates" in kwargs and kwargs["past_covariates"].shape[::2] != (b, t):
        raise ForecastBackendError(f"past_covariates {kwargs['past_covariates'].shape} != (B, C, {t})")
    for key in ("known_covariates", "categorical_known_covariates"):
        if key in kwargs and kwargs[key].shape[::2] != (b, t + horizon):
            raise ForecastBackendError(f"{key} {kwargs[key].shape} != (B, C, {t + horizon})")


# --------------------------------------------------------------------------- #
# Fallback baseline
# --------------------------------------------------------------------------- #
class BaselineQuantileForecaster:
    """Zero-drift log random walk with volatility from recent returns.

    Used only when local Timestral cannot load or run. Deliberately simple so its
    quantiles are easy to explain and act as a sanity benchmark.
    """

    def __init__(self, vol_window: int = 120):
        self.vol_window = vol_window

    def predict(self, context: np.ndarray, horizon: int, quantiles: tuple[float, ...]) -> dict[float, np.ndarray]:
        context = np.asarray(context, dtype=float)
        rets = np.diff(np.log(context[-(self.vol_window + 1):]))
        sigma = float(np.std(rets, ddof=1)) if len(rets) > 2 else 0.01
        steps = np.arange(1, horizon + 1)
        last = context[-1]
        return {q: last * np.exp(NormalDist().inv_cdf(q) * sigma * np.sqrt(steps)) for q in quantiles}


# --------------------------------------------------------------------------- #
# Engine (cached once per process)
# --------------------------------------------------------------------------- #
class ForecastEngine:
    def __init__(self) -> None:
        try:
            settings = config.timestral_settings()
        except Exception as exc:                   # e.g. an old config.py
            settings = {}
            self.client = TimestralLocalModel(settings)
            self.client._fail("config", exc, "config.py is from another version")
        else:
            self.client = TimestralLocalModel(settings)
            self.client.load()
        self.allow_fallback: bool = bool(settings.get("allow_fallback", True))
        self.baseline = BaselineQuantileForecaster()

    @property
    def primary_name(self) -> str:
        return ENGINE_TIMESTRAL if self.client.available else ENGINE_BASELINE

    @property
    def cache_key(self) -> str:
        """Changes when the engine changes, so cached forecasts never outlive a fix."""
        return (f"{ENGINE_VERSION}:{self.primary_name}:{self.client.model_id}:{self.client.device}:"
                f"fallback={getattr(self, 'allow_fallback', True)}")

    def predict(self, context: np.ndarray, horizon: int, quantiles: tuple[float, ...],
                conditioning: Optional[Conditioning] = None) -> tuple[dict[float, np.ndarray], str, str]:
        """Returns (quantile paths in price units, engine used, note)."""
        context = np.asarray(context, dtype=float)
        t = min(len(context), config.CONTEXT_LENGTH)
        context = context[-t:]
        cond = conditioning.trimmed(t, horizon) if conditioning is not None else None

        if self.client.available:
            try:
                positive = bool(np.all(context > 0))
                target = np.log(context) if positive else context   # log: scale-free, positive paths
                paths = self.client.predict(target, horizon, quantiles, cond)
                if positive:
                    paths = {q: np.exp(v) for q, v in paths.items()}
                where = f"local {self.client.model_id} on {self.client.device}"
                note = f"OK: {where}; conditioned on {cond.describe()}" if cond else f"OK: {where}"
                return _enforce_monotone(paths, quantiles), ENGINE_TIMESTRAL, note
            except Exception as exc:
                note = (f"FALLBACK: Timestral inference failed ({_short_exc(exc, 200)}); "
                        "zero-drift random-walk baseline used, so P50 is flat by construction")
        else:
            note = (f"FALLBACK: Timestral not loaded [{self.client.error_stage}] {self.client.error}; "
                    "zero-drift random-walk baseline used, so P50 is flat by construction")
        if not getattr(self, "allow_fallback", True):
            raise ForecastBackendError(note.replace("FALLBACK: ", "").split("; zero-drift")[0]
                                       + " (baseline disabled by TIMESTRAL_ALLOW_FALLBACK=false)")
        paths = self.baseline.predict(context, horizon, quantiles)
        return _enforce_monotone(paths, quantiles), ENGINE_BASELINE, note


@st.cache_resource(show_spinner="Loading Timestral-28M (first run downloads ~110 MB from Hugging Face)…")
def _load_engine(version: str) -> ForecastEngine:
    return ForecastEngine()


def get_forecast_engine() -> ForecastEngine:
    """One engine per process and engine version (cached via _load_engine)."""
    return _load_engine(ENGINE_VERSION)


def reload_forecast_engine() -> ForecastEngine:
    """Drop the cached engine (e.g. after installing timestral) and load again."""
    _load_engine.clear()
    _forecast_cached.clear()
    _backtest_cached.clear()
    return get_forecast_engine()


def _enforce_monotone(paths: dict[float, np.ndarray], quantiles: tuple[float, ...]) -> dict[float, np.ndarray]:
    """Sort across quantiles at each step so P10 <= P50 <= P90 always holds."""
    qs = sorted(quantiles)
    stacked = np.sort(np.vstack([paths[q] for q in qs]), axis=0)
    return {q: stacked[i] for i, q in enumerate(qs)}


# --------------------------------------------------------------------------- #
# Diagnostics: why a forecast might look flat
# --------------------------------------------------------------------------- #
FLAT_P50_THRESHOLD_PCT = 0.05     # total P50 range under 0.05% of start = visually flat


def _trailing_repeat(values: np.ndarray) -> int:
    """How many trailing points equal the last value (forward-filled / stale data)."""
    v = np.asarray(values, dtype=float)
    n = 1
    while n < len(v) and np.isclose(v[-1 - n], v[-1], rtol=0, atol=1e-12):
        n += 1
    return n


def forecast_diagnostics(values: np.ndarray, paths_lbl: dict[str, list], engine_used: str,
                         note: str, cond: Optional[Conditioning], client: TimestralLocalModel) -> dict[str, Any]:
    start = float(values[-1])
    p50 = np.asarray(paths_lbl["p50"], dtype=float)
    p10, p90 = np.asarray(paths_lbl["p10"]), np.asarray(paths_lbl["p90"])
    t = min(len(values), config.CONTEXT_LENGTH)
    recent = np.asarray(values[-61:], dtype=float)
    unique_recent = int(len(np.unique(np.round(recent, 8))))
    reasons = []
    if engine_used != ENGINE_TIMESTRAL:
        reasons.append("fallback baseline in use: its median is constant by design")
    stale = _trailing_repeat(values)
    if stale >= 3:
        reasons.append(f"last {stale} target values are identical (stale or forward-filled data)")
    if unique_recent < 20:
        reasons.append(f"only {unique_recent} distinct prices in the last 60 days (low-information context)")
    if cond is not None and not cond.peer_names:
        reasons.append("no peer-metal covariates available yet (open other metals once)")
    if cond is not None and not cond.macro_names:
        reasons.append("no macro covariates available (FRED unreachable and nothing stored)")
    p50_range = float((p50.max() - p50.min()) / start * 100)
    flat = p50_range < FLAT_P50_THRESHOLD_PCT
    if flat and engine_used == ENGINE_TIMESTRAL and len(reasons) == 0:
        reasons.append("model ran normally; a near-flat median is its honest call for a random-walk-like series")
    return {
        "engine": engine_used,
        "note": note,
        "client": client.status(),
        "inputs": {
            "target_points_used": t,
            "target_transform": "log" if np.all(values > 0) else "raw",
            "target_trailing_identical": stale,
            "distinct_prices_last_60d": unique_recent,
            "past_covariates": (None if cond is None or cond.past is None
                                else {"shape": [1, len(cond.past_names), t],
                                      "peer_metals": cond.peer_names, "macro": cond.macro_names,
                                      "nan_share": float(np.isnan(cond.past[:, -t:]).mean())}),
            "known_covariates": None if cond is None else {"shape": [1, len(cond.known_names), t + len(p50)],
                                                           "names": cond.known_names},
            "categorical_known_covariates": None if cond is None else {
                "shape": [1, len(cond.known_cat_names), t + len(p50)], "names": cond.known_cat_names},
        },
        "output": {
            "p50_change_pct": float((p50[-1] / start - 1) * 100),
            "p50_range_pct": p50_range,
            "p10_p90_width_pct_end": float((p90[-1] - p10[-1]) / start * 100),
            "flat_p50": flat,
        },
        "flatness_reasons": reasons,
    }


# --------------------------------------------------------------------------- #
# Cached forecast + backtest (engine identity is part of the cache key)
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=config.CACHE_TTL_SECONDS, show_spinner=False)
def _forecast_cached(metal_key: str, context: tuple[float, ...], last_date: str, horizon: int,
                     quantiles: tuple[float, ...], refresh_nonce: int, engine_key: str,
                     inputs_sig: str = "") -> dict[str, Any]:
    engine = get_forecast_engine()
    values = np.asarray(context, dtype=float)
    dates_ctx = context_dates(last_date, len(values))
    cond = build_conditioning(dates_ctx, horizon, peer_frame(metal_key, dates_ctx), macro_frame(dates_ctx))
    paths, engine_used, note = engine.predict(values, horizon, quantiles, cond)
    dates = pd.bdate_range(dates_ctx[-1] + pd.offsets.BDay(1), periods=horizon)
    q_lbl = {quantile_label(q): paths[q].round(6).tolist() for q in quantiles}
    return {
        "metal": metal_key,
        "start_date": last_date,
        "start_value": float(values[-1]),
        "dates": [d.date().isoformat() for d in dates],
        "quantiles": q_lbl,
        "engine": engine_used,
        "engine_note": note,
        "horizon": horizon,
        "conditioning": cond.summary() if engine_used == ENGINE_TIMESTRAL else None,
        "diagnostics": forecast_diagnostics(values, q_lbl, engine_used, note, cond, engine.client),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def forecast_metal(
    metal_key: str,
    context: tuple[float, ...],
    last_date: str,
    horizon: int = config.FORECAST_HORIZON,
    quantiles: tuple[float, ...] = config.QUANTILES,
    refresh_nonce: int = 0,
) -> dict[str, Any]:
    """30-step quantile forecast for one metal (native units), conditioned on peers + calendar."""
    return _forecast_cached(metal_key, tuple(context), last_date, horizon, tuple(quantiles),
                            refresh_nonce, get_forecast_engine().cache_key, inputs_signature())


@st.cache_data(ttl=config.CACHE_TTL_SECONDS, show_spinner=False)
def _backtest_cached(metal_key: str, values: tuple[float, ...], horizon: int, quantiles: tuple[float, ...],
                     n_origins: int, refresh_nonce: int, last_date: Optional[str],
                     engine_key: str, inputs_sig: str = "") -> dict[str, Any]:
    arr = np.asarray(values, dtype=float)
    engine = get_forecast_engine()
    qs = tuple(sorted(quantiles))
    lo_q, hi_q, mid_q = min(qs), max(qs), 0.5 if 0.5 in qs else qs[len(qs) // 2]

    all_dates = context_dates(last_date, len(arr))
    peers_all = peer_frame(metal_key, all_dates)
    macro_all = macro_frame(all_dates)

    abs_pct_err, dir_hits, dir_total, inside, n_points = [], 0, 0, 0, 0
    below_counts = {q: 0 for q in qs}
    engines_used: set[str] = set()
    notes: set[str] = set()
    windows = []

    for k in range(n_origins, 0, -1):
        origin = len(arr) - k * horizon
        if origin < config.MIN_CONTEXT_POINTS:
            continue
        ctx, actual = arr[:origin], arr[origin:origin + horizon]
        if len(actual) < horizon:
            continue
        dates_ctx = all_dates[:origin]
        cond = build_conditioning(dates_ctx, horizon, peers_all.loc[dates_ctx],
                                  macro_all.loc[dates_ctx])          # sliced at origin: no look-ahead
        paths, eng, note = engine.predict(ctx, horizon, qs, cond)
        engines_used.add(eng)
        if eng != ENGINE_TIMESTRAL:
            notes.add(note)
        p50, p_lo, p_hi = paths[mid_q], paths[lo_q], paths[hi_q]
        base = ctx[-1]

        abs_pct_err.extend(np.abs(p50 - actual) / np.abs(actual) * 100)
        pred_dir, act_dir = np.sign(p50 - base), np.sign(actual - base)
        mask = (pred_dir != 0) & (act_dir != 0)
        dir_hits += int(np.sum(pred_dir[mask] == act_dir[mask]))
        dir_total += int(np.sum(mask))
        inside += int(np.sum((actual >= p_lo) & (actual <= p_hi)))
        n_points += horizon
        for q in qs:
            below_counts[q] += int(np.sum(actual <= paths[q]))
        windows.append({"origin_index": int(origin), "origin_date": dates_ctx[-1].date().isoformat(),
                        "engine": eng, "mape": float(np.mean(np.abs(p50 - actual) / actual * 100))})

    if n_points == 0:
        return {"metal": metal_key, "available": False, "reason": "Not enough history for backtest"}

    return {
        "metal": metal_key,
        "available": True,
        "n_windows": len(windows),
        "n_points": n_points,
        "engines": sorted(engines_used),
        "fallback_notes": sorted(notes),
        "mape": float(np.mean(abs_pct_err)),
        "directional_hit_rate": (dir_hits / dir_total * 100) if dir_total else None,
        "coverage": inside / n_points * 100,
        "nominal_coverage": (hi_q - lo_q) * 100,
        "band": f"{quantile_label(lo_q).upper()}–{quantile_label(hi_q).upper()}",
        "calibration": [
            {"quantile": q, "label": quantile_label(q).upper(),
             "nominal": q * 100, "observed": below_counts[q] / n_points * 100}
            for q in qs
        ],
        "windows": windows,
    }


def backtest_metal(
    metal_key: str,
    values: tuple[float, ...],
    horizon: int = config.FORECAST_HORIZON,
    quantiles: tuple[float, ...] = config.QUANTILES,
    n_origins: int = config.BACKTEST_ORIGINS,
    refresh_nonce: int = 0,
    last_date: Optional[str] = None,
) -> dict[str, Any]:
    """Rolling-origin backtest: forecast from N past origins, score vs realized.

    Each origin sees only data up to that origin (target AND peer covariates).
    """
    return _backtest_cached(metal_key, tuple(values), horizon, tuple(quantiles), n_origins,
                            refresh_nonce, last_date, get_forecast_engine().cache_key, inputs_signature())


# --------------------------------------------------------------------------- #
# Structured chart payload (Streamlit now, Bklit UI props later)
# --------------------------------------------------------------------------- #
def build_chart_payload(
    histories: dict[str, dict],
    forecasts: dict[str, dict],
    metal_keys: list[str],
    mode: str,
    history_points: int,
    horizon_days: int,
    band: tuple[str, str] | None = ("p10", "p90"),
) -> dict[str, Any]:
    """Single source of truth for the chart.

    Plotly renders from this dict today; the same dict can be serialized to JSON
    and passed as props to a React (@bklitui/ui) chart component later.
    """
    series_out = []
    forecast_start = None
    native_units = {config.METALS[k].native_unit for k in metal_keys}
    dual_axis = mode == DisplayMode.NATIVE and len(native_units) > 1
    if mode == DisplayMode.NATIVE:
        left_unit = config.Unit.USD_MT if config.Unit.USD_MT in native_units else config.Unit.USD_OZT
    elif mode == DisplayMode.USD_KG:
        left_unit = config.Unit.USD_KG
    else:
        left_unit = "Index (forecast start = 100)"
    for key in metal_keys:
        spec = config.METALS[key]
        hist = histories[key]["series"].iloc[-history_points:]
        fc = forecasts[key]
        base = fc["start_value"]
        forecast_start = forecast_start or fc["start_date"]

        hist_vals = to_display(hist.values, spec, mode, base)
        fq = {lbl: to_display(np.asarray(v[:horizon_days]), spec, mode, base) for lbl, v in fc["quantiles"].items()}
        axis = "right" if (dual_axis and spec.native_unit == config.Unit.USD_OZT) else "left"

        forecast_rows = []
        for i, d in enumerate(fc["dates"][:horizon_days]):
            row = {"date": d}
            row.update({lbl: round(float(vals[i]), 4) for lbl, vals in fq.items()})
            forecast_rows.append(row)

        series_out.append({
            "id": key,
            "label": spec.name,
            "color": spec.color,
            "unit": display_unit(spec, mode),
            "nativeUnit": spec.native_unit,
            "benchmark": spec.benchmark,
            "axis": axis,
            "status": histories[key]["status"],
            "engine": fc["engine"],
            "startValueNative": round(base, 4),
            "history": [{"date": d.date().isoformat(), "value": round(float(v), 4)}
                        for d, v in zip(hist.index, hist_vals)],
            "forecast": forecast_rows,
        })

    return {
        "schema": "commodity-forecast-chart/v1",
        "generatedAt": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "displayMode": mode,
        "frequency": config.FORECAST_FREQ,
        "horizon": horizon_days,
        "forecastStart": forecast_start,
        "axes": {"left": left_unit, "right": config.Unit.USD_OZT if dual_axis else None},
        "band": {"lower": band[0], "upper": band[1]} if band else None,
        "median": "p50",
        "series": series_out,
    }
