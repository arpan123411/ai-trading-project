"""Statistical arbitrage: ETH vs BTC on 5-minute bars.

    python scripts/run_pairs.py [days=180] [cost_bps=10]

Pre-committed grid (all 18 combos count as trials): vol/OLS window x entry z x exit z.
Costs are charged per leg on turnover, so a round trip pays ~4 legs of cost.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantlab import engle_granger, format_report, pairs_backtest, sharpe_ratio  # noqa: E402
from quantlab.crypto import fetch_candles  # noqa: E402
from quantlab.validate import validate_returns  # noqa: E402
from quantlab.walk_forward import param_combos  # noqa: E402

BPD = 288
P = BPD * 365


def main(days=180, cost=10.0):
    btc = fetch_candles("BTC_USDT", "5m", n_bars=days * BPD)["close"]
    eth = fetch_candles("ETH_USDT", "5m", n_bars=days * BPD)["close"]
    both = pd.concat([eth.rename("eth"), btc.rename("btc")], axis=1).dropna()
    eth, btc = both["eth"], both["btc"]
    print(f"{len(both)} aligned bars {both.index[0]:%Y-%m-%d} -> {both.index[-1]:%Y-%m-%d}")
    print(f"return correlation (5m): {eth.pct_change().corr(btc.pct_change()):.3f}")

    print("\n--- Is the pair cointegrated, and is it stable? (Engle-Granger, 5% crit -3.34) ---")
    full = engle_granger(np.log(eth), np.log(btc))
    print(f"full sample: beta={full['beta']:.3f} ADF={full['adf_stat']:.2f} coint={full['cointegrated_5pct']} "
          f"half-life={full['half_life']:.0f} bars ({full['half_life'] / BPD:.1f} days)")
    blocks = np.array_split(np.arange(len(both)), 6)
    for i, b in enumerate(blocks):
        r = engle_granger(np.log(eth.iloc[b]), np.log(btc.iloc[b]))
        print(f"  block {i + 1} ({both.index[b[0]]:%m-%d}..{both.index[b[-1]]:%m-%d}): beta={r['beta']:.2f} "
              f"ADF={r['adf_stat']:6.2f} coint={str(r['cointegrated_5pct']):5} half-life={r['half_life'] / BPD:6.1f}d")

    grid = {"window": [288, 864, 2016], "entry": [2.0, 2.5, 3.0], "exit": [0.25, 0.75]}
    combos = param_combos(grid)
    rets = [pairs_backtest(eth, btc, cost_bps=cost, **p) for p in combos]
    rep = validate_returns(combos, rets, market_returns=btc.pct_change(),
                           train=BPD * 30, test=BPD * 7, periods=P)
    print(f"\n--- Validation, cost {cost} bps per leg ---")
    print(format_report(rep))

    best = rep["best_params"]
    print(f"\nCost sensitivity for best params {best}:")
    for bps in (0, 1, 2, 5, 10):
        r = pairs_backtest(eth, btc, cost_bps=bps, **best)
        print(f"  {bps:>2} bps/leg -> Sharpe {sharpe_ratio(r, periods=P):7.2f}   total {np.expm1(r.sum()):+8.1%}")
    gross = pairs_backtest(eth, btc, cost_bps=0, **best)
    print(f"  (gross mean daily return {gross.mean() * BPD:+.4%}; a round trip across 2 legs in + 2 out pays ~4x the per-leg cost)")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 180, float(a[1]) if len(a) > 1 else 10.0)
