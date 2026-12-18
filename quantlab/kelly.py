"""Kelly criterion position sizing."""
from __future__ import annotations

import numpy as np

from ._stats import golden_section


def kelly_binary(p_win: float, payoff_ratio: float) -> float:
    """Classic Kelly fraction f* = p - (1 - p) / b.

    ``payoff_ratio`` b = average win / average loss. Negative result means the
    bet has negative edge (do not bet); it is returned as-is.
    """
    if not 0.0 <= p_win <= 1.0:
        raise ValueError("p_win must be in [0, 1]")
    if payoff_ratio <= 0:
        raise ValueError("payoff_ratio must be positive")
    return p_win - (1.0 - p_win) / payoff_ratio


def kelly_from_returns(returns, max_leverage: float = 5.0, fraction: float = 1.0) -> dict:
    """Kelly leverage that maximises mean log growth of the given returns.

    Solves max_f mean(log(1 + f * r)) numerically (exact for the sample, not
    the mu/sigma^2 approximation, which is also returned). ``fraction`` scales
    the result (0.5 = half-Kelly, the usual practical choice because Kelly is
    very sensitive to estimation error).
    """
    r = np.asarray(returns, dtype=float)
    r = r[~np.isnan(r)]
    if r.size < 2:
        raise ValueError("need at least 2 returns")
    var = r.var(ddof=1)
    approx = float(r.mean() / var) if var > 0 else 0.0

    worst = r.min()
    upper = max_leverage if worst >= 0 else min(max_leverage, 0.999 / -worst)

    def neg_growth(f: float) -> float:
        return -float(np.mean(np.log1p(f * r)))

    # mean log growth is concave in f, so golden-section search finds the max.
    f_opt = golden_section(neg_growth, 0.0, upper)
    growth = -neg_growth(f_opt)
    f_star = float(f_opt) if growth > 1e-12 else 0.0
    return {
        "full_kelly": f_star,
        "applied": f_star * fraction,
        "approx_mu_over_var": approx,
        "growth_rate_at_full": float(growth) if f_star > 0 else 0.0,
        "fraction": fraction,
    }
