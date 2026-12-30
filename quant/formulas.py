"""Core quantitative-finance formulas for the trading bot.

All functions accept plain Python sequences or numpy arrays of prices/returns
(oldest first) and depend only on numpy and the standard library.

`periods_per_year` sets the annualisation factor: 252 for daily equities,
365 for daily crypto, 365 * 24 for hourly crypto, and so on.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Sequence

import numpy as np

ArrayLike = Sequence[float] | np.ndarray

TRADING_DAYS = 252
CRYPTO_DAYS = 365


def _as_array(x: ArrayLike, name: str, min_len: int = 1) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if arr.size < min_len:
        raise ValueError(f"{name} needs at least {min_len} values, got {arr.size}")
    return arr


# --------------------------------------------------------------------------- #
# 1. Returns
# --------------------------------------------------------------------------- #
def simple_returns(prices: ArrayLike) -> np.ndarray:
    """R_t = (P_t - P_{t-1}) / P_{t-1}. Output is one element shorter than input."""
    p = _as_array(prices, "prices", 2)
    return p[1:] / p[:-1] - 1.0


def log_returns(prices: ArrayLike) -> np.ndarray:
    """r_t = ln(P_t / P_{t-1}). Additive across time."""
    p = _as_array(prices, "prices", 2)
    if np.any(p <= 0):
        raise ValueError("prices must be positive for log returns")
    return np.diff(np.log(p))


def cumulative_return(returns: ArrayLike) -> float:
    """Total compounded return from a series of simple returns."""
    r = _as_array(returns, "returns")
    return float(np.prod(1.0 + r) - 1.0)


# --------------------------------------------------------------------------- #
# 2. Volatility
# --------------------------------------------------------------------------- #
def volatility(returns: ArrayLike, periods_per_year: int = TRADING_DAYS) -> float:
    """Annualised volatility: sigma = std(returns, ddof=1) * sqrt(N)."""
    r = _as_array(returns, "returns", 2)
    return float(np.std(r, ddof=1) * math.sqrt(periods_per_year))


# --------------------------------------------------------------------------- #
# 3. Sharpe ratio
# --------------------------------------------------------------------------- #
def sharpe_ratio(
    returns: ArrayLike,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Annualised Sharpe = mean(excess return) / std(excess return) * sqrt(N).

    `risk_free_rate` is an annual rate; it is converted to a per-period rate.
    Returns 0.0 when the returns have zero variance.
    """
    r = _as_array(returns, "returns", 2)
    rf_per_period = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess = r - rf_per_period
    sd = np.std(excess, ddof=1)
    if sd == 0:
        return 0.0
    return float(np.mean(excess) / sd * math.sqrt(periods_per_year))


def sortino_ratio(
    returns: ArrayLike,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> float:
    """Annualised Sortino = mean(excess) / downside deviation * sqrt(N).

    Like Sharpe, but only returns below the risk-free rate count as risk.
    Downside deviation = sqrt(mean(min(excess, 0)^2)) over all periods.
    Returns inf when there are no losing periods and the mean is positive.
    """
    r = _as_array(returns, "returns", 2)
    rf_per_period = (1.0 + risk_free_rate) ** (1.0 / periods_per_year) - 1.0
    excess = r - rf_per_period
    downside = math.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    mean = float(np.mean(excess))
    if downside == 0:
        return float("inf") if mean > 0 else 0.0
    return mean / downside * math.sqrt(periods_per_year)


# --------------------------------------------------------------------------- #
# Value at Risk
# --------------------------------------------------------------------------- #
def value_at_risk(
    returns: ArrayLike, confidence: float = 0.95, method: str = "historical"
) -> float:
    """One-period VaR as a positive loss fraction (0.03 = "lose at most 3%").

    With 95% confidence, losses should not exceed this on 95% of periods.
    method: "historical" (empirical quantile) or "parametric" (normal fit).
    Multiply by position value for a currency amount; for a horizon of h
    periods, the parametric VaR scales roughly by sqrt(h).
    """
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence must be between 0.5 and 1")
    r = _as_array(returns, "returns", 2)
    if method == "historical":
        q = float(np.quantile(r, 1.0 - confidence))
    elif method == "parametric":
        z = NormalDist().inv_cdf(1.0 - confidence)
        q = float(np.mean(r) + z * np.std(r, ddof=1))
    else:
        raise ValueError("method must be 'historical' or 'parametric'")
    return max(0.0, -q)


def conditional_var(returns: ArrayLike, confidence: float = 0.95) -> float:
    """CVaR / Expected Shortfall: average loss on the periods worse than VaR."""
    if not 0.5 < confidence < 1.0:
        raise ValueError("confidence must be between 0.5 and 1")
    r = _as_array(returns, "returns", 2)
    cutoff = np.quantile(r, 1.0 - confidence)
    tail = r[r <= cutoff]
    return max(0.0, -float(tail.mean()))


# --------------------------------------------------------------------------- #
# 4. Beta and CAPM
# --------------------------------------------------------------------------- #
def beta(asset_returns: ArrayLike, market_returns: ArrayLike) -> float:
    """beta = Cov(R_asset, R_market) / Var(R_market)."""
    a = _as_array(asset_returns, "asset_returns", 2)
    m = _as_array(market_returns, "market_returns", 2)
    if a.size != m.size:
        raise ValueError("asset_returns and market_returns must be the same length")
    var_m = np.var(m, ddof=1)
    if var_m == 0:
        raise ValueError("market returns have zero variance")
    return float(np.cov(a, m, ddof=1)[0, 1] / var_m)


def capm_expected_return(
    beta_value: float, market_return: float, risk_free_rate: float = 0.0
) -> float:
    """E[R_i] = R_f + beta * (E[R_m] - R_f)."""
    return risk_free_rate + beta_value * (market_return - risk_free_rate)


# --------------------------------------------------------------------------- #
# 5. Kelly criterion
# --------------------------------------------------------------------------- #
def kelly_fraction(
    win_prob: float, win_loss_ratio: float, fraction: float = 1.0
) -> float:
    """Kelly bet size f* = (b*p - q) / b, scaled by `fraction` (e.g. 0.5 = half Kelly).

    Never returns a negative value: a negative edge means "don't trade" (0.0).
    """
    if not 0.0 <= win_prob <= 1.0:
        raise ValueError("win_prob must be between 0 and 1")
    if win_loss_ratio <= 0:
        raise ValueError("win_loss_ratio must be positive")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    q = 1.0 - win_prob
    f = (win_loss_ratio * win_prob - q) / win_loss_ratio
    return max(0.0, f) * fraction


def kelly_from_returns(trade_returns: ArrayLike, fraction: float = 1.0) -> float:
    """Estimate Kelly size from a history of per-trade returns."""
    r = _as_array(trade_returns, "trade_returns")
    wins, losses = r[r > 0], r[r < 0]
    if wins.size == 0:
        return 0.0
    if losses.size == 0:
        return fraction  # no losing trades observed: capped at full allocation
    p = wins.size / (wins.size + losses.size)
    b = wins.mean() / abs(losses.mean())
    return kelly_fraction(p, b, fraction)


# --------------------------------------------------------------------------- #
# 6. Z-score (mean reversion)
# --------------------------------------------------------------------------- #
def zscore(values: ArrayLike) -> float:
    """z of the latest value against the whole series: (x - mean) / std."""
    v = _as_array(values, "values", 2)
    sd = np.std(v, ddof=1)
    if sd == 0:
        return 0.0
    return float((v[-1] - v.mean()) / sd)


def rolling_zscore(values: ArrayLike, window: int) -> np.ndarray:
    """Rolling z-score; the first `window - 1` entries are NaN."""
    v = _as_array(values, "values")
    if window < 2:
        raise ValueError("window must be at least 2")
    out = np.full(v.size, np.nan)
    for i in range(window - 1, v.size):
        w = v[i - window + 1 : i + 1]
        sd = np.std(w, ddof=1)
        out[i] = 0.0 if sd == 0 else (v[i] - w.mean()) / sd
    return out


def zscore_signal(z: float, entry: float = 2.0, exit: float = 0.5) -> int:
    """Mean-reversion signal: +1 = buy (z far below mean), -1 = sell, 0 = flat.

    |z| between `exit` and `entry` also returns 0; the caller decides whether
    to hold an existing position in that band.
    """
    if entry <= exit:
        raise ValueError("entry threshold must exceed exit threshold")
    if z <= -entry:
        return 1
    if z >= entry:
        return -1
    return 0


# --------------------------------------------------------------------------- #
# 7. Black-Scholes
# --------------------------------------------------------------------------- #
def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def black_scholes(
    spot: float,
    strike: float,
    time_to_expiry: float,
    rate: float,
    sigma: float,
    option_type: str = "call",
) -> float:
    """European option price.

    time_to_expiry is in years, rate and sigma are annual (continuous) rates.
    """
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive")
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")
    if time_to_expiry <= 0 or sigma <= 0:
        # At/after expiry or no volatility: intrinsic value of the forward.
        disc_k = strike * math.exp(-rate * max(time_to_expiry, 0.0))
        return max(spot - disc_k, 0.0) if option_type == "call" else max(disc_k - spot, 0.0)

    sqrt_t = math.sqrt(time_to_expiry)
    d1 = (math.log(spot / strike) + (rate + 0.5 * sigma**2) * time_to_expiry) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    disc_k = strike * math.exp(-rate * time_to_expiry)
    if option_type == "call":
        return spot * _norm_cdf(d1) - disc_k * _norm_cdf(d2)
    return disc_k * _norm_cdf(-d2) - spot * _norm_cdf(-d1)


# --------------------------------------------------------------------------- #
# 8. Geometric Brownian Motion (Monte Carlo)
# --------------------------------------------------------------------------- #
def simulate_gbm(
    s0: float,
    mu: float,
    sigma: float,
    n_steps: int,
    n_paths: int = 1000,
    dt: float = 1.0 / TRADING_DAYS,
    seed: int | None = None,
) -> np.ndarray:
    """Simulate price paths of dS = mu*S dt + sigma*S dW.

    Returns an array of shape (n_paths, n_steps + 1); column 0 is s0.
    mu and sigma are annual; dt is the step length in years.
    """
    if s0 <= 0:
        raise ValueError("s0 must be positive")
    if n_steps < 1 or n_paths < 1:
        raise ValueError("n_steps and n_paths must be at least 1")
    rng = np.random.default_rng(seed)
    shocks = rng.standard_normal((n_paths, n_steps))
    log_steps = (mu - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * shocks
    log_paths = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(log_steps, axis=1)], axis=1)
    return s0 * np.exp(log_paths)


# --------------------------------------------------------------------------- #
# 9. Drawdown
# --------------------------------------------------------------------------- #
def drawdown_series(prices: ArrayLike) -> np.ndarray:
    """(P_t - running_max) / running_max at every point; values are <= 0."""
    p = _as_array(prices, "prices")
    running_max = np.maximum.accumulate(p)
    return p / running_max - 1.0


def max_drawdown(prices: ArrayLike) -> float:
    """Worst peak-to-trough decline as a negative fraction (e.g. -0.25 = -25%)."""
    return float(drawdown_series(prices).min())


# --------------------------------------------------------------------------- #
# Convenience: one-call performance report
# --------------------------------------------------------------------------- #
def performance_summary(
    prices: ArrayLike,
    risk_free_rate: float = 0.0,
    periods_per_year: int = TRADING_DAYS,
) -> dict[str, float]:
    """Key metrics for an equity curve or price series."""
    p = _as_array(prices, "prices", 3)
    r = simple_returns(p)
    years = r.size / periods_per_year
    total = float(p[-1] / p[0] - 1.0)
    cagr = (1.0 + total) ** (1.0 / years) - 1.0 if total > -1.0 else -1.0
    mdd = max_drawdown(p)
    return {
        "total_return": total,
        "cagr": cagr,
        "volatility": volatility(r, periods_per_year),
        "sharpe": sharpe_ratio(r, risk_free_rate, periods_per_year),
        "sortino": sortino_ratio(r, risk_free_rate, periods_per_year),
        "var_95": value_at_risk(r, 0.95),
        "cvar_95": conditional_var(r, 0.95),
        "max_drawdown": mdd,
        "calmar": cagr / abs(mdd) if mdd < 0 else float("inf"),
    }
