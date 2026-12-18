"""Cross-sectional momentum across many assets.

Each rebalance: rank eligible coins by trailing return, hold the top quantile
(and optionally short the bottom). Everything uses data up to the rebalance bar
only; ``backtest_weights`` applies the one-bar lag.

KNOWN BIAS (cannot be fixed from the data we have): only coins that are listed
*today* have history, so coins that crashed and were delisted are missing.
That flatters the long side. Treat positive results as upper bounds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

STABLES = {"USDC", "DAI", "TUSD", "USDP", "BUSD", "PYUSD", "FDUSD", "USDD", "EURT", "PAXG", "XAUT"}


def build_panel(frames: dict[str, pd.DataFrame], min_bars: int = 120,
                exclude_stables: bool = True, min_ann_vol: float = 0.10,
                periods: int = 365) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(close, dollar_volume) wide frames, one column per coin, daily UTC index."""
    closes, dvols = {}, {}
    for sym, df in frames.items():
        base = sym.split("_")[0]
        if len(df) < min_bars or (exclude_stables and base in STABLES):
            continue
        c = df["close"].astype(float)
        if c.pct_change().std() * np.sqrt(periods) < min_ann_vol:  # pegged / stable-like
            continue
        c.index = c.index.normalize()
        closes[base] = c[~c.index.duplicated(keep="last")]
        dv = (df["close"] * df["volume"]).astype(float)
        dv.index = dv.index.normalize()
        dvols[base] = dv[~dv.index.duplicated(keep="last")]
    close = pd.DataFrame(closes).sort_index()
    return close, pd.DataFrame(dvols).reindex(close.index)


def point_in_time_universe(close: pd.DataFrame, dollar_vol: pd.DataFrame, top_n: int = 30,
                           window: int = 30, min_history: int = 90) -> pd.DataFrame:
    """Boolean frame: coin is eligible at t if it has >= ``min_history`` days of data up to t
    and its trailing mean dollar volume ranks in the top ``top_n`` among eligible coins."""
    history = close.notna().cumsum()
    liq = dollar_vol.rolling(window, min_periods=max(10, window // 3)).mean()
    liq = liq.where(history >= min_history)
    rank = liq.rank(axis=1, ascending=False, method="first")
    return (rank <= top_n) & liq.notna()


def momentum_weights(close: pd.DataFrame, lookback: int = 28, quantile: float = 0.2,
                     long_short: bool = True, rebalance_every: int = 7, skip: int = 0,
                     universe: pd.DataFrame | None = None, min_assets: int = 10) -> pd.DataFrame:
    """Target weights. long_short: +0.5 spread over the top group, -0.5 over the bottom (gross 1).
    long-only: +1.0 spread over the top group. Weights are held between rebalances."""
    score = close.shift(skip) / close.shift(skip + lookback) - 1.0
    w = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    for i in range(0, len(close), rebalance_every):
        s = score.iloc[i]
        ok = s.notna()
        if universe is not None:
            ok &= universe.iloc[i]
        row = pd.Series(0.0, index=close.columns)
        if ok.sum() >= min_assets:
            ranked = s[ok].sort_values(ascending=False)
            k = max(1, int(round(len(ranked) * quantile)))
            if long_short:
                row[ranked.index[:k]] = 0.5 / k
                row[ranked.index[-k:]] = -0.5 / k
            else:
                row[ranked.index[:k]] = 1.0 / k
        w.iloc[i] = row.values
    return w.ffill().fillna(0.0)


def backtest_weights(close: pd.DataFrame, weights: pd.DataFrame, cost_bps: float = 10.0) -> pd.Series:
    """Daily portfolio returns. Weights decided at bar t earn bar t+1's returns.
    Cost is charged per unit of turnover (sum of |change in weight|). Weights are
    treated as re-set to target each day (ignores intra-hold drift; small at weekly rebalance)."""
    ret = close.pct_change(fill_method=None).fillna(0.0)
    held = weights.shift(1).fillna(0.0)
    turnover = held.diff().abs().fillna(0.0).sum(axis=1)
    return (held * ret).sum(axis=1) - turnover * cost_bps / 1e4


def equal_weight_market(close: pd.DataFrame, universe: pd.DataFrame | None = None) -> pd.Series:
    """Equal-weight return of eligible coins (eligibility known the day before)."""
    ret = close.pct_change(fill_method=None)
    if universe is not None:
        ret = ret.where(universe.shift(1).fillna(False))
    return ret.mean(axis=1).fillna(0.0)
