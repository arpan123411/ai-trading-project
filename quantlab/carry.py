"""Funding-rate carry: long spot + short perpetual (delta-neutral), collect funding.

Per unit of notional, one day's P&L while hedged is
    (spot return) - (perp return) + (funding received).
Funding > 0 means longs pay shorts, so the short leg earns it; funding < 0 means the
hedged position PAYS. The price legs nearly cancel; what is left is funding plus basis drift.

Units assumption (documented, not guaranteed): the exchange's funding value is treated as a
fraction of notional per HOUR. If it were quoted per longer interval the true carry would be
smaller, so results here are an upper bound.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def daily_funding(rate_hourly: pd.Series, drop_incomplete: bool = True) -> pd.Series:
    """Funding earned by a short per UTC day = sum of 24 hourly rates.
    Missing hours are forward-filled from the previous rate (gaps are <= 6h in the data)."""
    h = rate_hourly.sort_index().resample("1h").last().ffill()
    d = h.resample("1D").sum()
    if drop_incomplete and len(d):
        last_day = h.index[-1].normalize()
        if h.index[-1].hour != 23:
            d = d[d.index < last_day]
    return d


def funding_signal(funding_daily: pd.Series, window: int = 7, annual_threshold: float = 0.05,
                   periods: int = 365) -> pd.Series:
    """1.0 when the trailing mean daily funding (annualised) exceeds the threshold, else 0.0.
    Uses data up to and including day t; ``carry_returns`` applies the one-day lag."""
    trailing = funding_daily.rolling(window).mean() * periods
    return (trailing > annual_threshold).astype(float).where(trailing.notna(), 0.0)


def carry_returns(spot: pd.Series, perp: pd.Series, funding_daily: pd.Series,
                  signal: pd.Series | None = None, cost_bps: float = 10.0,
                  return_components: bool = False, cash_yield: float = 0.0, periods: int = 365):
    """Daily return per unit of hedged notional.

    ``signal``: 1 = hold the hedge, 0 = flat (None = always on). It is lagged one day.
    ``cost_bps`` is charged per leg per side: entering or exiting the hedge trades two legs,
    so each switch costs 2 * cost_bps of notional. ``cash_yield`` (annual) is earned while flat,
    so an on/off filter is compared fairly with always-on.
    Pass inputs already sliced to the evaluation window so the entry cost falls inside it.
    """
    df = pd.concat([spot.rename("s"), perp.rename("p"), funding_daily.rename("f")], axis=1).dropna()
    r_s, r_p = df["s"].pct_change(), df["p"].pct_change()
    sig = pd.Series(1.0, index=df.index) if signal is None else signal.reindex(df.index).fillna(0.0)
    held = sig.shift(1).fillna(0.0)
    price_leg = (r_s - r_p).fillna(0.0)
    fund_leg = df["f"]
    turnover = held.diff().abs()
    turnover.iloc[0] = abs(held.iloc[0])
    cost = turnover * 2.0 * cost_bps / 1e4
    ret = held * (price_leg + fund_leg) - cost + (1.0 - held) * cash_yield / periods
    if return_components:
        return ret, pd.DataFrame({"funding": held * fund_leg, "basis_price": held * price_leg, "cost": -cost})
    return ret
