"""Statistical arbitrage: cointegration test and a pairs-trading backtest."""
from __future__ import annotations

import numpy as np
import pandas as pd

# Engle-Granger critical values (2 series, constant), asymptotic (MacKinnon).
EG_CRITICAL = {"1%": -3.90, "5%": -3.34, "10%": -3.04}


def ols_hedge_ratio(y, x) -> tuple[float, float]:
    """Return (alpha, beta) from y = alpha + beta * x."""
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(coef[0]), float(coef[1])


def adf_statistic(x, lags: int = 1) -> float:
    """Augmented Dickey-Fuller t-statistic (constant, ``lags`` lagged differences)."""
    x = np.asarray(x, dtype=float)
    dx = np.diff(x)
    y = dx[lags:]
    cols = [np.ones_like(y), x[lags:-1]] + [dx[lags - j: len(dx) - j] for j in range(1, lags + 1)]
    X = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    dof = len(y) - X.shape[1]
    cov = resid @ resid / dof * np.linalg.inv(X.T @ X)
    return float(coef[1] / np.sqrt(cov[1, 1]))


def half_life(spread) -> float:
    """Mean-reversion half-life (bars) from dS = a + b*S_{t-1}. inf if not mean-reverting."""
    s = np.asarray(spread, dtype=float)
    b = np.polyfit(s[:-1], np.diff(s), 1)[0]
    if b >= 0:
        return float("inf")
    if b <= -1:
        return 0.0
    return float(-np.log(2) / np.log1p(b))


def engle_granger(y, x, lags: int = 1) -> dict:
    """Engle-Granger two-step cointegration test on (log) prices.

    CAUTION: the critical values assume you tested ONE pre-chosen pair. If you
    scanned many pairs, some will pass by chance: correct the decision with
    ``multiple_testing`` (this is multiple-testing bias again).
    """
    alpha, beta = ols_hedge_ratio(y, x)
    spread = np.asarray(y, dtype=float) - alpha - beta * np.asarray(x, dtype=float)
    stat = adf_statistic(spread, lags)
    return {"alpha": alpha, "beta": beta, "adf_stat": stat, "critical": EG_CRITICAL,
            "cointegrated_5pct": stat < EG_CRITICAL["5%"], "half_life": half_life(spread)}


def pairs_backtest(y, x, window: int = 60, entry: float = 2.0, exit: float = 0.5,
                   cost_bps: float = 5.0) -> pd.Series:
    """Mean-reversion pairs strategy on log prices, no look-ahead.

    Hedge ratio = rolling OLS slope; z-score = current residual of that window's
    fit divided by the fit's residual std.
    Enter long spread (long y, short beta*x) at z < -entry, short at z > entry,
    flatten when |z| < exit. Positions are lagged one bar before earning P&L;
    costs are charged on both legs' turnover.
    """
    ly = np.log(pd.Series(y, dtype=float))
    lx = np.log(pd.Series(x, dtype=float))
    # Window-local OLS: beta, and the current point's residual vs that fit. Using
    # the residual (not ly - beta*lx on raw levels) keeps beta noise from
    # leaking into the spread through the large price level.
    cov = ly.rolling(window).cov(lx)
    var_x = lx.rolling(window).var()
    var_y = ly.rolling(window).var()
    beta = cov / var_x
    resid = (ly - ly.rolling(window).mean()) - beta * (lx - lx.rolling(window).mean())
    resid_sd = np.sqrt((var_y - beta * cov).clip(lower=1e-12))
    z = resid / resid_sd

    pos = np.zeros(len(z))
    state = 0.0
    zv = z.to_numpy()
    for i in range(len(zv)):
        if np.isnan(zv[i]):
            pos[i] = 0.0
            continue
        if state == 0.0:
            if zv[i] > entry:
                state = -1.0
            elif zv[i] < -entry:
                state = 1.0
        elif abs(zv[i]) < exit:
            state = 0.0
        pos[i] = state
    pos = pd.Series(pos, index=ly.index)

    held = pos.shift(1).fillna(0.0)
    b_prev = beta.shift(1).fillna(0.0)
    pnl = held * (ly.diff() - b_prev * lx.diff()).fillna(0.0)
    legs_turnover = (held.diff().abs() * (1.0 + b_prev.abs())).fillna(0.0)
    return pnl - legs_turnover * cost_bps / 1e4
