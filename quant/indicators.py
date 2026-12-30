"""Technical indicators: EMA, RSI, ATR and Bollinger Bands.

Inputs are price arrays ordered oldest first. Outputs have the same length as
the input, with NaN where there is not yet enough history (the "warm-up").
"""

from __future__ import annotations

import numpy as np

from .formulas import ArrayLike, _as_array


def _check_period(period: int) -> None:
    if period < 1:
        raise ValueError("period must be at least 1")


def sma(values: ArrayLike, period: int) -> np.ndarray:
    """Simple moving average; first `period - 1` values are NaN."""
    _check_period(period)
    v = _as_array(values, "values")
    out = np.full(v.size, np.nan)
    if v.size >= period:
        csum = np.cumsum(np.insert(v, 0, 0.0))
        out[period - 1 :] = (csum[period:] - csum[:-period]) / period
    return out


def _smooth(values: np.ndarray, period: int, alpha: float) -> np.ndarray:
    """Exponential smoothing seeded with the SMA of the first `period` values."""
    out = np.full(values.size, np.nan)
    if values.size < period:
        return out
    out[period - 1] = values[:period].mean()
    for i in range(period, values.size):
        out[i] = alpha * values[i] + (1.0 - alpha) * out[i - 1]
    return out


def ema(values: ArrayLike, period: int) -> np.ndarray:
    """Exponential moving average, alpha = 2 / (period + 1), seeded with an SMA."""
    _check_period(period)
    v = _as_array(values, "values")
    return _smooth(v, period, 2.0 / (period + 1))


def rsi(prices: ArrayLike, period: int = 14) -> np.ndarray:
    """Relative Strength Index (Wilder), 0-100.

    RSI = 100 - 100 / (1 + avg_gain / avg_loss). Conventional reading:
    above 70 = overbought, below 30 = oversold. First `period` values are NaN.
    """
    _check_period(period)
    p = _as_array(prices, "prices")
    out = np.full(p.size, np.nan)
    if p.size <= period:
        return out
    delta = np.diff(p)
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)
    alpha = 1.0 / period
    avg_gain = _smooth(gains, period, alpha)
    avg_loss = _smooth(losses, period, alpha)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / avg_loss
        values = 100.0 - 100.0 / (1.0 + rs)
    # No losses -> 100; no movement at all -> neutral 50.
    values = np.where(avg_loss == 0, np.where(avg_gain == 0, 50.0, 100.0), values)
    values[np.isnan(avg_gain)] = np.nan
    out[1:] = values
    return out


def true_range(high: ArrayLike, low: ArrayLike, close: ArrayLike) -> np.ndarray:
    """TR = max(high - low, |high - prev_close|, |low - prev_close|)."""
    h = _as_array(high, "high")
    lo = _as_array(low, "low")
    c = _as_array(close, "close")
    if not (h.size == lo.size == c.size):
        raise ValueError("high, low and close must be the same length")
    tr = h - lo
    if c.size > 1:
        prev = c[:-1]
        tr[1:] = np.maximum.reduce([tr[1:], np.abs(h[1:] - prev), np.abs(lo[1:] - prev)])
    return tr


def atr(high: ArrayLike, low: ArrayLike, close: ArrayLike, period: int = 14) -> np.ndarray:
    """Average True Range (Wilder smoothing). First `period - 1` values are NaN.

    Common use: stop-loss distance = k * ATR, or position size = risk / ATR.
    """
    _check_period(period)
    return _smooth(true_range(high, low, close), period, 1.0 / period)


def bollinger_bands(
    prices: ArrayLike, period: int = 20, num_std: float = 2.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (lower, middle, upper) bands: SMA ± num_std * rolling std (ddof=0)."""
    _check_period(period)
    p = _as_array(prices, "prices")
    middle = sma(p, period)
    std = np.full(p.size, np.nan)
    for i in range(period - 1, p.size):
        std[i] = p[i - period + 1 : i + 1].std()
    return middle - num_std * std, middle, middle + num_std * std


def percent_b(prices: ArrayLike, period: int = 20, num_std: float = 2.0) -> np.ndarray:
    """%B = (price - lower) / (upper - lower): 0 = on lower band, 1 = on upper band."""
    p = _as_array(prices, "prices")
    lower, _, upper = bollinger_bands(p, period, num_std)
    width = upper - lower
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(width == 0, 0.5, (p - lower) / width)
