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
