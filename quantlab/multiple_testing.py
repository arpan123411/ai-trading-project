"""Multiple-testing bias: p-value corrections and the Deflated Sharpe Ratio.

If you try N strategies / parameter sets and keep the best, its Sharpe is
inflated by selection. Everything here corrects for that.
"""
from __future__ import annotations

import numpy as np

from ._stats import kurtosis_raw, norm_cdf, norm_ppf, skew

EULER_GAMMA = 0.5772156649015329


def bonferroni(pvalues, alpha: float = 0.05) -> dict:
    p = np.asarray(pvalues, dtype=float)
    adj = np.minimum(p * p.size, 1.0)
    return {"adjusted": adj, "reject": adj < alpha}


def holm(pvalues, alpha: float = 0.05) -> dict:
    """Holm step-down: uniformly more powerful than Bonferroni, same guarantee."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj_sorted = np.maximum.accumulate((m - np.arange(m)) * p[order])
    adj = np.empty(m)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return {"adjusted": adj, "reject": adj < alpha}


def benjamini_hochberg(pvalues, alpha: float = 0.05) -> dict:
    """Benjamini-Hochberg: controls the false discovery *rate* (less strict)."""
    p = np.asarray(pvalues, dtype=float)
    m = p.size
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    adj_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.empty(m)
    adj[order] = np.minimum(adj_sorted, 1.0)
    return {"adjusted": adj, "reject": adj < alpha}


def expected_max_sharpe(n_trials: int, var_sharpe: float) -> float:
    """Expected maximum per-period Sharpe among ``n_trials`` skill-less strategies.

    Bailey & Lopez de Prado (2014). ``var_sharpe`` is the cross-trial variance
    of the (per-period, non-annualised) Sharpe ratios.
    """
    if n_trials < 2:
        return 0.0
    n = float(n_trials)
    return float(np.sqrt(var_sharpe) * ((1 - EULER_GAMMA) * norm_ppf(1 - 1 / n)
                                        + EULER_GAMMA * norm_ppf(1 - 1 / (n * np.e))))


def probabilistic_sharpe_ratio(sr: float, sr_benchmark: float, n_obs: int,
                               skew: float = 0.0, kurt: float = 3.0) -> float:
    """P(true Sharpe > benchmark). All Sharpes per-period; ``kurt`` is raw (normal = 3)."""
    denom = np.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    return norm_cdf((sr - sr_benchmark) * np.sqrt(n_obs - 1) / denom)


def deflated_sharpe_ratio(returns, trial_sharpes, n_trials: int | None = None) -> dict:
    """Probability the selected strategy's skill is real after accounting for selection.

    returns:        per-period returns of the strategy you picked.
    trial_sharpes:  per-period (non-annualised) Sharpe of EVERY config you tried.
    A DSR above ~0.95 is the usual bar. Below that, the result is consistent
    with luck given how many things were tried.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    trials = np.asarray(trial_sharpes, dtype=float)
    n = n_trials or trials.size
    sr = r.mean() / r.std(ddof=1) if r.std(ddof=1) > 0 else 0.0
    sr0 = expected_max_sharpe(n, float(np.var(trials, ddof=1)) if trials.size > 1 else 0.0)
    dsr = probabilistic_sharpe_ratio(sr, sr0, r.size, skew(r), kurtosis_raw(r))
    return {"dsr": dsr, "sharpe_per_period": float(sr), "benchmark_max_sharpe": sr0,
            "n_trials": int(n), "significant_95": dsr > 0.95}


def effective_trials(trial_returns) -> float:
    """Effective number of independent trials from a (n_trials, n_obs) return matrix.

    Parameter grids are highly correlated (SMA 20/100 vs 21/100 are nearly the
    same strategy), so counting every config as an independent trial
    over-penalises. The participation ratio of the correlation-matrix
    eigenvalues, (sum l)^2 / sum l^2, is 1 for identical trials and N for
    independent ones. It is a heuristic, not a proof; it never exceeds N.
    """
    m = np.asarray(trial_returns, dtype=float)
    keep = m.std(axis=1) > 0
    m = m[keep]
    if m.shape[0] < 2:
        return 1.0
    eig = np.clip(np.linalg.eigvalsh(np.corrcoef(m)), 0.0, None)
    return float(max(1.0, eig.sum() ** 2 / np.sum(eig ** 2)))
