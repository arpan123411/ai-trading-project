"""Volatility clustering: tests, EWMA and GARCH(1,1)."""
from __future__ import annotations

import numpy as np

from ._stats import ar1_filter, chi2_sf, nelder_mead


def autocorrelation(x, lags: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    denom = np.sum(x ** 2)
    return np.array([np.sum(x[k:] * x[:-k]) / denom for k in range(1, lags + 1)])


def ljung_box(x, lags: int = 10) -> dict:
    """Ljung-Box test of H0: no autocorrelation up to ``lags``."""
    x = np.asarray(x, dtype=float)
    n = x.size
    ac = autocorrelation(x, lags)
    q = n * (n + 2) * np.sum(ac ** 2 / (n - np.arange(1, lags + 1)))
    return {"statistic": float(q), "p_value": float(chi2_sf(q, lags)), "lags": lags}


def volatility_clustering_test(returns, lags: int = 10) -> dict:
    """Ljung-Box on r and on r^2.

    Returns are typically uncorrelated (p large) while squared returns are
    strongly correlated (p ~ 0): that gap *is* volatility clustering.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    return {"returns": ljung_box(r, lags), "squared_returns": ljung_box(r ** 2, lags),
            "clustering_detected": ljung_box(r ** 2, lags)["p_value"] < 0.05}


def ewma_volatility(returns, lam: float = 0.94) -> np.ndarray:
    """RiskMetrics EWMA volatility (per-period).

    NOTE: the first ~30 values are seeded from the variance of the first 30
    returns, which is slight look-ahead. For trading signals use
    ``strategies.vol_target_positions`` (strictly causal) instead.
    """
    r = np.asarray(returns, dtype=float)
    r = np.nan_to_num(r)
    var0 = np.var(r[: min(30, r.size)]) or np.var(r) or 1e-12
    u = (1 - lam) * r[:-1] ** 2
    v = ar1_filter(u, lam, var0)
    return np.sqrt(np.concatenate([[var0], v]))


def _garch_variance(x: np.ndarray, omega: float, alpha: float, beta: float) -> np.ndarray:
    s0 = x.var()
    u = omega + alpha * x[:-1] ** 2
    v = ar1_filter(u, beta, s0)
    return np.concatenate([[s0], v])


def fit_garch11(returns) -> dict:
    """Gaussian quasi-MLE for GARCH(1,1): s2_t = omega + alpha*e_{t-1}^2 + beta*s2_{t-1}.

    Works on demeaned returns in percent internally for conditioning, results
    are reported in the original units.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 100:
        raise ValueError("need at least 100 returns to fit GARCH")
    x = (r - r.mean()) * 100.0
    var = x.var()

    def unpack(u):
        # unconstrained -> omega > 0, 0 < persistence < 0.9999, alpha in (0, persistence)
        sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))  # noqa: E731
        persistence = 0.9999 * sig(u[1])
        alpha = persistence * sig(u[2])
        return float(np.exp(u[0])), float(alpha), float(persistence - alpha)

    def nll(u):
        omega, alpha, beta = unpack(u)
        s2 = _garch_variance(x, omega, alpha, beta)
        if np.any(s2 <= 0) or not np.all(np.isfinite(s2)):
            return 1e12
        return 0.5 * float(np.sum(np.log(2 * np.pi * s2) + x ** 2 / s2))

    # start: alpha=0.05, beta=0.90 (persistence 0.95), omega implied by the sample variance
    start = np.array([np.log(var * 0.05), np.log(0.95 / 0.0499), np.log(0.05 / 0.90)])
    u_best, f_best = nelder_mead(nll, start, step=0.3)
    u_best, f_best = nelder_mead(nll, u_best, step=0.05)  # restart to escape a collapsed simplex
    omega, alpha, beta = unpack(u_best)
    s2 = _garch_variance(x, omega, alpha, beta)
    next_s2 = omega + alpha * x[-1] ** 2 + beta * s2[-1]
    persistence = alpha + beta
    return {
        "omega": float(omega / 1e4), "alpha": float(alpha), "beta": float(beta),
        "persistence": float(persistence),
        "long_run_vol": float(np.sqrt(omega / (1 - persistence)) / 100) if persistence < 1 else float("nan"),
        "cond_vol": np.sqrt(s2) / 100.0,
        "next_period_vol": float(np.sqrt(next_s2) / 100.0),
        "log_likelihood": float(-f_best),
        "converged": bool(np.isfinite(f_best) and f_best < 1e11),
    }
