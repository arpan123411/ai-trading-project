"""Strategies built on top of the base signals."""
from __future__ import annotations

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
