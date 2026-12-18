"""Does volatility targeting beat buy-and-hold on BTC? (daily full history + 5-minute)

    python scripts/run_voltarget.py [cost_bps=10]

Pre-committed primary variant: 30-day vol half-life, no leverage (cap 1.0), target 50% annual vol.
Other variants are sensitivity checks. Comparison is paired (same bars) over the same
post-warm-up sample, with a block-bootstrap interval on the Sharpe difference.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantlab import backtest, max_drawdown, sharpe_ratio  # noqa: E402
from quantlab.bootstrap import paired_sharpe_difference  # noqa: E402
from quantlab.crypto import fetch_candles  # noqa: E402
from quantlab.metrics import annualised_return  # noqa: E402
from quantlab.strategies import vol_target_positions  # noqa: E402

PRIMARY = {"halflife_days": 30, "cap": 1.0}
GRID = [{"halflife_days": h, "cap": c} for h in (10, 30) for c in (1.0, 2.0)]


def evaluate(name, close, bars_per_day, cost, block):
    periods = bars_per_day * 365
    print(f"\n=== {name}: {len(close)} bars {close.index[0]:%Y-%m-%d} -> {close.index[-1]:%Y-%m-%d} "
          f"({len(close) / bars_per_day / 365:.1f} yrs), cost {cost} bps ===")
    rows = []
    warm = 60 * bars_per_day  # common start after the slowest vol warm-up
    bh = backtest(close, pd.Series(1.0, index=close.index), cost_bps=0)
    bh_cmp = bh.iloc[warm:]
    def stats(label, r, turnover):
        return {"label": label, "ann_ret": annualised_return(r, periods), "vol": r.std() * np.sqrt(periods),
                "sharpe": sharpe_ratio(r, periods=periods), "maxDD": max_drawdown(r), "turnover/yr": turnover}
    rows.append(stats("buy & hold", bh_cmp, 0.0))
    results = {}
    for g in GRID:
        pos = vol_target_positions(close, target_vol=0.5, halflife=g["halflife_days"] * bars_per_day,
                                   cap=g["cap"], periods=periods, rebalance_every=bars_per_day)
        r = backtest(close, pos, cost_bps=cost).iloc[warm:]
        turn = pos.iloc[warm:].diff().abs().sum() / (len(r) / periods)
        tag = f"VT hl={g['halflife_days']}d cap={g['cap']}" + (" *primary*" if g == PRIMARY else "")
        rows.append(stats(tag, r, turn))
        results[tuple(g.values())] = r
    df = pd.DataFrame(rows).set_index("label")
    fmt = df.copy()
    for c in ("ann_ret", "vol", "maxDD"):
        fmt[c] = df[c].map("{:.1%}".format)
    fmt["sharpe"] = df["sharpe"].map("{:.2f}".format)
    fmt["turnover/yr"] = df["turnover/yr"].map("{:.1f}x".format)
    print(fmt.to_string())
    print("\nPaired Sharpe difference vs buy & hold (95% block-bootstrap CI):")
    for g in GRID:
        d = paired_sharpe_difference(results[tuple(g.values())], bh_cmp, periods=periods,
                                     block_size=block, n_boot=1500, seed=0)
        star = " *primary*" if g == PRIMARY else ""
        print(f"  hl={g['halflife_days']:>2}d cap={g['cap']}: {d['difference']:+.2f}  "
              f"[{d['low']:+.2f}, {d['high']:+.2f}]  significant={d['significant']}{star}")


def main(cost=10.0):
    daily = fetch_candles("BTC_USDT", "1D", n_bars=4000)["close"]
    evaluate("BTC daily", daily, 1, cost, block=20)
    m5 = fetch_candles("BTC_USDT", "5m", n_bars=180 * 288)["close"]
    evaluate("BTC 5-minute", m5, 288, cost, block=288)


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 10.0)
