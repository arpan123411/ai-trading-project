"""Performance metrics: Sharpe, Sortino, drawdown."""
from __future__ import annotations

import numpy as np


def _clean(x) -> np.ndarray:
    a = np.asarray(x, dtype=float).ravel()
    return a[~np.isnan(a)]


def sharpe_ratio(returns, rf: float = 0.0, periods: int = 252) -> float:
    """Annualised Sharpe ratio. ``rf`` is the annual risk-free rate."""
    r = _clean(returns) - rf / periods
    if r.size < 2:
        return 0.0
    sd = r.std(ddof=1)
    return 0.0 if sd == 0 else float(r.mean() / sd * np.sqrt(periods))


def sortino_ratio(returns, rf: float = 0.0, periods: int = 252) -> float:
    """Annualised Sortino ratio (target = risk-free rate).

    Denominator is the downside deviation sqrt(mean(min(r - target, 0)^2)),
    so upside volatility is not penalised.
    """
    r = _clean(returns) - rf / periods
    if r.size < 2:
        return 0.0
    downside = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    if downside == 0:
        return float("inf") if r.mean() > 0 else 0.0
    return float(r.mean() / downside * np.sqrt(periods))


def equity_curve(returns, start: float = 1.0) -> np.ndarray:
    return start * np.cumprod(1.0 + _clean(returns))


def max_drawdown(returns) -> float:
    """Maximum peak-to-trough loss as a negative fraction (e.g. -0.25)."""
    r = _clean(returns)
    if r.size == 0:
        return 0.0
    eq = np.concatenate([[1.0], np.cumprod(1.0 + r)])
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1.0).min())


def annualised_return(returns, periods: int = 252) -> float:
    r = _clean(returns)
    if r.size == 0:
        return 0.0
    growth = np.prod(1.0 + r)
    return float(growth ** (periods / r.size) - 1.0) if growth > 0 else -1.0


def alpha_beta(strategy_returns, asset_returns, periods: int = 252) -> dict:
    """Regress strategy returns on the asset's: separates market exposure from skill.

    ``beta`` is the average directional exposure. ``alpha_returns`` = strategy
    minus beta * asset; its Sharpe/t-stat is what the strategy earns *beyond*
    simply being long or short the market. A strategy whose whole edge is
    "short in a bear market" has beta < 0 and alpha near zero.
    """
    s = np.asarray(strategy_returns, dtype=float)
    a = np.asarray(asset_returns, dtype=float)
    ok = ~(np.isnan(s) | np.isnan(a))
    s, a = s[ok], a[ok]
    var = a.var(ddof=1)
    beta = float(np.cov(s, a, ddof=1)[0, 1] / var) if var > 0 else 0.0
    alpha_ret = s - beta * a
    return {"beta": beta, "alpha_returns": alpha_ret, "alpha_sharpe": sharpe_ratio(alpha_ret, periods=periods),
            "r_squared": float(np.corrcoef(s, a)[0, 1] ** 2) if s.std() > 0 and a.std() > 0 else 0.0}
