"""Cross-sectional momentum on Crypto.com USDT spot pairs (daily).

    python scripts/run_xsmom.py [cost_bps=10] [top_n=30]

Pre-committed (all 8 combos count as trials): lookback {7,14,28,56} x {long/short, long-only}.
Fixed: top/bottom 20%, weekly rebalance, point-in-time top-N liquidity universe.
Primary: lookback 28, long/short. Long/short needs perpetual futures (funding NOT modelled).
SURVIVORSHIP: delisted coins are absent, so results are upper bounds.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantlab import format_report, sharpe_ratio  # noqa: E402
from quantlab.bootstrap import paired_sharpe_difference  # noqa: E402
from quantlab.crosssection import (backtest_weights, build_panel, equal_weight_market,  # noqa: E402
                                   momentum_weights, point_in_time_universe)
from quantlab.crypto import list_usdt_spot, load_universe  # noqa: E402
from quantlab.validate import validate_returns  # noqa: E402

P = 365


def main(cost=10.0, top_n=30):
    frames = load_universe("1D", 4000, symbols=list_usdt_spot(), verbose=False)
    close, dvol = build_panel(frames)
    uni = point_in_time_universe(close, dvol, top_n=top_n)
    n_elig = uni.sum(axis=1)
    start = n_elig[n_elig >= 10].index[0]
    print(f"{close.shape[1]} coins after filters; eligible universe >=10 coins from {start:%Y-%m-%d} "
          f"to {close.index[-1]:%Y-%m-%d}; median eligible {int(n_elig.loc[start:].median())}")
    close, uni = close.loc[start:], uni.loc[start:]
    market = equal_weight_market(close, uni)

    combos, rets = [], []
    for lb in (7, 14, 28, 56):
        for ls in (True, False):
            w = momentum_weights(close, lookback=lb, quantile=0.2, long_short=ls, rebalance_every=7, universe=uni)
            combos.append({"lookback": lb, "long_short": ls})
            rets.append(backtest_weights(close, w, cost))
    print(f"\n{len(close)} days, cost {cost} bps. Equal-weight universe Sharpe {sharpe_ratio(market, periods=P):.2f}")
    print("All 8 variants (no cherry-picking):")
    for c, r in zip(combos, rets):
        tag = " *primary*" if c == {"lookback": 28, "long_short": True} else ""
        print(f"  lookback {c['lookback']:>2}d {'long/short' if c['long_short'] else 'long-only '}"
              f"  Sharpe {sharpe_ratio(r, periods=P):6.2f}  ann.ret {np.expm1(r.mean() * P):+7.1%}{tag}")

    rep = validate_returns(combos, rets, market_returns=market, train=365, test=90, periods=P)
    print("\n" + format_report(rep))

    # long-only top group vs simply holding the equal-weight universe (paired)
    lo = [(c, r) for c, r in zip(combos, rets) if not c["long_short"]]
    print("\nLong-only momentum vs equal-weight universe (paired Sharpe difference, 95% CI):")
    for c, r in lo:
        d = paired_sharpe_difference(r.loc[market.index], market, periods=P, block_size=20, n_boot=1500, seed=0)
        print(f"  lookback {c['lookback']:>2}d: {d['difference']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}] "
              f"significant={d['significant']}")

    best = rep["best_params"]
    r = rets[combos.index(best)]
    h = len(r) // 2
    print(f"\nBest variant {best}: first-half Sharpe {sharpe_ratio(r.iloc[:h], periods=P):.2f}, "
          f"second-half {sharpe_ratio(r.iloc[h:], periods=P):.2f}")
    print("Reminder: survivorship bias (missing delisted coins) inflates these results; "
          "shorting needs perps and funding is not modelled.")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(float(a[0]) if a else 10.0, int(a[1]) if len(a) > 1 else 30)
