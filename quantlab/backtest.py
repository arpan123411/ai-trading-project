"""Minimal vectorised backtester and a reference strategy."""
from __future__ import annotations

import numpy as np
import pandas as pd


def backtest(prices, positions, cost_bps: float = 0.0) -> pd.Series:
    """Per-period strategy returns.

    ``positions[t]`` is the position decided with information up to and
    including bar ``t``; it earns the return of bar ``t+1``. The one-bar lag
    is applied here, so strategies must NOT shift their own signals.
    ``cost_bps`` is charged per unit of turnover.
    """
    prices = pd.Series(prices, dtype=float)
    pos = pd.Series(np.asarray(positions, dtype=float), index=prices.index).fillna(0.0)
    ret = prices.pct_change().fillna(0.0)
    held = pos.shift(1).fillna(0.0)
    turnover = held.diff().abs().fillna(0.0)
    return held * ret - turnover * cost_bps / 1e4


def sma_crossover(prices, fast: int = 20, slow: int = 100, long_short: bool = False) -> pd.Series:
    """Trend-following signal: long when fast SMA > slow SMA.

    Causal (uses only data up to ``t``). Invalid grids (fast >= slow) yield a
    flat position so they can be searched safely.
    """
    prices = pd.Series(prices, dtype=float)
    if fast >= slow:
        return pd.Series(0.0, index=prices.index)
    f = prices.rolling(fast).mean()
    s = prices.rolling(slow).mean()
    valid = s.notna()
    off = -1.0 if long_short else 0.0
    sig = pd.Series(np.where(f > s, 1.0, off), index=prices.index)
    return sig.where(valid, 0.0)
