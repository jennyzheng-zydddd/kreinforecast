"""Timestral-28M running in-process on CPU, plus an explicit trend and monthly-seasonality overlay."""
from __future__ import annotations

import os

import numpy as np
from timestral import TimestralForecaster

MODEL_NAME = "timestral-28m"
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)

# Overlay settings, chosen by a rolling backtest on 5 years of gold/platinum/rhodium (2026-11-27):
# vs Timestral alone, pinball loss +0.8% at 30 days and -1.1% at 60 days, with about 2x more visible movement.
# Stronger settings (undamped trend, full-weight seasonality) made errors 6-30% worse.
TREND_WINDOW = 120     # business days used to estimate the recent log-price slope
TREND_DAMPING = 0.95   # per-day damping: the trend fades instead of extrapolating forever
SEASON_WEIGHT = 0.5    # shrink the noisy monthly profile halfway towards zero
MIN_SEASON_DAYS = 500  # ~2 years: below this the monthly profile is pure noise and is skipped

_model: TimestralForecaster | None = None


def load_model() -> TimestralForecaster:
    """Load once per process. MODEL_PATH is a local dir (baked into the image) or a Hugging Face repo id."""
    global _model
    if _model is None:
        _model = TimestralForecaster.from_pretrained(
            os.environ.get("MODEL_PATH", "mistralai/Timestral-28M"), device="cpu"
        )
    return _model


def _trend(logp: np.ndarray, horizon: int) -> np.ndarray:
    """Cumulative damped trend: OLS slope of the last TREND_WINDOW log prices."""
    window = logp[-TREND_WINDOW:]
    slope = np.polyfit(np.arange(len(window)), window, 1)[0]
    k = np.arange(1, horizon + 1)
    return slope * TREND_DAMPING * (1 - TREND_DAMPING ** k) / (1 - TREND_DAMPING)


def _seasonality(dates: np.ndarray, logp: np.ndarray, future: np.ndarray) -> np.ndarray:
    """Cumulative monthly seasonal drift: mean daily log return per calendar month, minus the overall mean."""
    if len(logp) < MIN_SEASON_DAYS:
        return np.zeros(len(future))
    returns = np.diff(logp)
    months = dates[1:].astype("datetime64[M]").astype(int) % 12
    profile = np.array([returns[months == m].mean() if np.any(months == m) else returns.mean()
                        for m in range(12)]) - returns.mean()
    return SEASON_WEIGHT * np.cumsum(profile[future.astype("datetime64[M]").astype(int) % 12])


def predict(dates: np.ndarray, prices: np.ndarray, future: np.ndarray) -> dict[float, np.ndarray]:
    """Quantile paths for the business days in `future`, from a daily price series.

    symmetric_averaging=False: use the model's direct forecast only, instead of averaging it with the
    mirrored forecast of -prices (the library default), which smooths the trajectory.
    The trend + seasonality overlay shifts every quantile by the same factor, so band widths stay Timestral's.
    """
    horizon = len(future)
    fc = load_model().forecast(prices.astype(np.float32), prediction_length=horizon, symmetric_averaging=False)
    logp = np.log(prices)
    shift = np.exp(_trend(logp, horizon) + _seasonality(dates, logp, future))
    return {q: fc.quantile(q).reshape(-1).cpu().numpy().astype(float) * shift for q in QUANTILES}
