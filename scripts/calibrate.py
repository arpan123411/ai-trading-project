"""How often does the validator's deflated-Sharpe check pass noise vs real trends?

    python scripts/calibrate.py [n_seeds]

Run this before trusting any verdict: it measures the false-positive rate
(noise declared real) and power (real trend detected) of the DSR check.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantlab import sma_crossover
from quantlab.data import random_walk_prices, trending_prices
from quantlab.multiple_testing import deflated_sharpe_ratio, effective_trials
from quantlab.walk_forward import all_param_returns

GRID = {"fast": [5, 10, 20, 30, 40], "slow": [50, 80, 120, 160, 200]}


def dsr_both(prices):
    _, rets = all_param_returns(prices, sma_crossover, GRID, 2.0)
    m = np.array([r.to_numpy() for r in rets])
    sd = m.std(axis=1, ddof=1)
    live = sd > 0
    sh = m[live].mean(axis=1) / sd[live]
    best = int(np.argmax(sh))
    n_eff = max(2, int(round(effective_trials(m[live]))))
    return (deflated_sharpe_ratio(m[live][best], sh)["dsr"],
            deflated_sharpe_ratio(m[live][best], sh, n_trials=n_eff)["dsr"])


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    for name, make in (("noise (no edge)", lambda s: random_walk_prices(2500, seed=s)),
                       ("real trends", lambda s: trending_prices(2500, persistence=0.995, seed=s))):
        res = np.array([dsr_both(make(s)) for s in range(1, n + 1)])
        print(f"{name:16s} DSR>0.95  raw count: {np.mean(res[:, 0] > .95):4.0%}   "
              f"effective count: {np.mean(res[:, 1] > .95):4.0%}   ({n} seeds)")
