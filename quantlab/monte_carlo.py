"""Monte Carlo simulation of price paths and of strategy equity curves."""
from __future__ import annotations

import numpy as np


def simulate_gbm(s0: float = 100.0, mu: float = 0.08, sigma: float = 0.2,
                 n_steps: int = 252, n_paths: int = 1000,
                 dt: float = 1 / 252, seed: int | None = None) -> np.ndarray:
    """Geometric Brownian motion paths, shape (n_paths, n_steps + 1)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, n_steps))
    log_ret = (mu - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z
    paths = s0 * np.exp(np.cumsum(log_ret, axis=1))
    return np.hstack([np.full((n_paths, 1), s0), paths])


def monte_carlo_equity(returns, n_sims: int = 5000, mode: str = "bootstrap",
                       dd_threshold: float = 0.20, seed: int | None = None) -> dict:
    """Resample a strategy's returns to see the *range* of outcomes.

    mode="shuffle":   permute the order (same final equity, different drawdown
                      path -> answers "how bad could the drawdown have been?").
    mode="bootstrap": draw with replacement (final equity varies too).
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 2:
        raise ValueError("need at least 2 returns")
    rng = np.random.default_rng(seed)
    if mode == "shuffle":
        sims = rng.permuted(np.tile(r, (n_sims, 1)), axis=1)
    elif mode == "bootstrap":
        sims = rng.choice(r, size=(n_sims, r.size), replace=True)
    else:
        raise ValueError("mode must be 'shuffle' or 'bootstrap'")

    equity = np.cumprod(1.0 + sims, axis=1)
    peak = np.maximum.accumulate(np.maximum(equity, 1.0), axis=1)
    max_dd = (equity / peak - 1.0).min(axis=1)
    final = equity[:, -1] - 1.0
    pct = lambda a, q: float(np.percentile(a, q))  # noqa: E731
    return {
        "mode": mode,
        "n_sims": n_sims,
        "final_return": {"p5": pct(final, 5), "median": pct(final, 50), "p95": pct(final, 95)},
        "max_drawdown": {"p5_worst": pct(max_dd, 5), "median": pct(max_dd, 50), "p95_mild": pct(max_dd, 95)},
        "prob_loss": float(np.mean(final < 0)),
        f"prob_drawdown_worse_than_{int(dd_threshold * 100)}pct": float(np.mean(max_dd < -dd_threshold)),
    }
