"""Hypothesis tests: is the strategy's edge distinguishable from luck?"""
from __future__ import annotations

import numpy as np

from ._stats import t_sf


def mean_return_ttest(returns) -> dict:
    """One-sided t-test of H0: mean return <= 0.

    Assumes roughly independent returns; with autocorrelation the p-value is
    too optimistic (prefer ``position_permutation_test`` or a block bootstrap).
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 3 or r.std(ddof=1) == 0:
        return {"t_stat": 0.0, "p_value": 1.0, "mean": float(r.mean()) if r.size else 0.0, "n": int(r.size)}
    t = float(r.mean() / (r.std(ddof=1) / np.sqrt(r.size)))
    return {"t_stat": t, "p_value": float(t_sf(t, r.size - 1)),
            "mean": float(r.mean()), "n": int(r.size)}


def position_permutation_test(prices_returns, positions, n_perm: int = 2000,
                              seed: int | None = None) -> dict:
    """Permutation test of the signal itself.

    Randomly circular-shifts the position series against the asset returns.
    That keeps the signal's own persistence (it holds positions for a while)
    but destroys any real timing skill. The p-value is the fraction of random
    alignments that earn at least as much as the real one.

    ``prices_returns``: asset returns per bar. ``positions``: position decided
    at the end of each bar (lag is applied internally, as in ``backtest``).
    """
    ret = np.asarray(prices_returns, dtype=float)
    pos = np.asarray(positions, dtype=float)
    if ret.shape != pos.shape:
        raise ValueError("returns and positions must have the same length")
    ret = np.nan_to_num(ret)
    held = np.concatenate([[0.0], pos[:-1]])
    n = ret.size
    obs = float(np.mean(held * ret))
    rng = np.random.default_rng(seed)
    shifts = rng.integers(max(1, n // 20), n - max(1, n // 20), size=n_perm)
    null = np.array([np.mean(np.roll(held, s) * ret) for s in shifts])
    p = (1 + int(np.sum(null >= obs))) / (n_perm + 1)
    return {"observed_mean": obs, "null_mean": float(null.mean()), "p_value": float(p), "n_perm": n_perm}
