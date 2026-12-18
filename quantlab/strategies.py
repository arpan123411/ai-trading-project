"""Strategies built on top of the base signals."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import sma_crossover
from .regimes import causal_vol_regime

GATES = {0: "always", 1: "high-vol only", 2: "low-vol only"}


def regime_filtered_trend(prices, fast: int = 12, slow: int = 144, gate: int = 0,
                          window: int = 288, long_short: bool = True,
                          min_history: int | None = None) -> pd.Series:
    """SMA-crossover trend signal, switched on/off by a *causal* volatility regime.

    gate 0: always trade. gate 1: trade only when rolling vol is above its own
    expanding median ("high-vol regime"). gate 2: only when below ("low-vol").
    Flat while the regime is unknown (first ``min_history`` bars). Every input
    uses data up to bar t only, so the series is safe for walk-forward.
    """
    prices = pd.Series(prices, dtype=float)
    base = sma_crossover(prices, fast, slow, long_short=long_short)
    if gate == 0:
        return base
    regime = causal_vol_regime(prices.pct_change(), window=window,
                               min_history=min_history or 2 * window)
    on = regime == (1.0 if gate == 1 else 0.0)  # NaN compares False -> flat
    return base.where(on, 0.0)


def vol_target_positions(prices, target_vol: float = 0.5, halflife: float = 30.0, cap: float = 1.0,
                         periods: int = 365, rebalance_every: int = 1,
                         min_history: int | None = None) -> pd.Series:
    """Long-only exposure scaled to hit an annual volatility target.

    weight_t = min(cap, target_vol / forecast_vol_t), forecast = EWMA of squared
    returns up to and including bar t (``halflife`` in bars), annualised with
    ``periods`` bars per year. ``cap=1`` means no leverage (only ever de-risk).
    Weights are updated every ``rebalance_every`` bars and held in between to
    limit turnover. Flat until ``min_history`` bars exist (no warm-up look-ahead).
    """
    prices = pd.Series(prices, dtype=float)
    r = prices.pct_change()
    alpha = 1.0 - 0.5 ** (1.0 / halflife)
    min_history = min_history or max(30, int(halflife))
    var = (r ** 2).ewm(alpha=alpha, adjust=False, min_periods=min_history).mean()
    ann_vol = np.sqrt(var * periods)
    w = (target_vol / ann_vol).clip(upper=cap)
    if rebalance_every > 1:
        keep = pd.Series(np.arange(len(w)) % rebalance_every == 0, index=w.index)
        w = w.where(keep).ffill()
    return w.fillna(0.0)
