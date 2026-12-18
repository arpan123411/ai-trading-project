"""Bootstrap confidence intervals for any performance statistic."""
from __future__ import annotations

from typing import Callable

import numpy as np

from .metrics import sharpe_ratio


def bootstrap_distribution(returns, stat: Callable = sharpe_ratio, n_boot: int = 2000,
                           block_size: int = 1, seed: int | None = None) -> np.ndarray:
    """Distribution of ``stat`` over circular block-bootstrap resamples.

    ``block_size=1`` is the classic iid bootstrap. Use a larger block (e.g.
    10-20 for daily data) when returns are autocorrelated or volatility
    clusters, otherwise the interval is too narrow.
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    n = r.size
    if n < 2:
        raise ValueError("need at least 2 returns")
    b = max(1, min(int(block_size), n))
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // b)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(b)).reshape(n_boot, -1)[:, :n] % n
    samples = r[idx]
    return np.array([stat(s) for s in samples])


def bootstrap_ci(returns, stat: Callable = sharpe_ratio, n_boot: int = 2000,
                 block_size: int = 1, confidence: float = 0.95,
                 seed: int | None = None) -> dict:
    """Percentile confidence interval for ``stat``."""
    dist = bootstrap_distribution(returns, stat, n_boot, block_size, seed)
    a = (1 - confidence) / 2
    low, high = np.percentile(dist, [100 * a, 100 * (1 - a)])
    return {
        "point": float(stat(returns)),
        "low": float(low),
        "high": float(high),
        "confidence": confidence,
        "prob_stat_le_0": float(np.mean(dist <= 0)),
    }


def paired_sharpe_difference(strategy, benchmark, periods: int = 252, n_boot: int = 2000,
                             block_size: int = 1, confidence: float = 0.95,
                             seed: int | None = None) -> dict:
    """Is the strategy's Sharpe really different from the benchmark's?

    Resamples the SAME bars for both series (paired), so the shared market
    noise cancels. Returns the difference Sharpe(strategy) - Sharpe(benchmark)
    with a block-bootstrap interval. If the interval contains 0, the apparent
    improvement is indistinguishable from luck.
    """
    a = np.asarray(strategy, dtype=float)
    b = np.asarray(benchmark, dtype=float)
    if a.shape != b.shape:
        raise ValueError("series must have equal length")
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    n = a.size
    bs = max(1, min(int(block_size), n))
    rng = np.random.default_rng(seed)
    n_blocks = -(-n // bs)
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(bs)).reshape(n_boot, -1)[:, :n] % n
    diffs = np.array([sharpe_ratio(a[i], periods=periods) - sharpe_ratio(b[i], periods=periods) for i in idx])
    lo, hi = np.percentile(diffs, [100 * (1 - confidence) / 2, 100 * (1 + confidence) / 2])
    point = sharpe_ratio(a, periods=periods) - sharpe_ratio(b, periods=periods)
    return {"difference": float(point), "low": float(lo), "high": float(hi),
            "prob_better": float(np.mean(diffs > 0)), "significant": bool(lo > 0 or hi < 0)}
