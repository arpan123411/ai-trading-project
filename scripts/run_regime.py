"""Does gating a trend signal by volatility regime produce a real edge on BTC 5m?

    python scripts/run_regime.py [days=180] [cost_bps=10]

Pre-committed grid (every combination counts as a trial in the deflated Sharpe):
fast x slow x gate(always/high-vol/low-vol) x vol window, long/short only.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantlab import backtest, format_report, sharpe_ratio, validate_strategy  # noqa: E402
from quantlab.crypto import fetch_candles  # noqa: E402
from quantlab.strategies import GATES, regime_filtered_trend  # noqa: E402
from quantlab.walk_forward import all_param_returns  # noqa: E402

BPD = 288
P = BPD * 365


def main(days=180, cost=10.0):
    df = fetch_candles("BTC_USDT", "5m", n_bars=days * BPD)
    c = df["close"]
    print(f"{len(c)} bars {c.index[0]:%Y-%m-%d} -> {c.index[-1]:%Y-%m-%d} ({len(c) / BPD:.0f} days), "
          f"buy&hold {c.iloc[-1] / c.iloc[0] - 1:+.1%}, constant-short Sharpe "
          f"{sharpe_ratio(-c.pct_change(), periods=P):.2f}, constant-long Sharpe {sharpe_ratio(c.pct_change(), periods=P):.2f}")
    grid = {"fast": [12, 48], "slow": [144, 576], "gate": [0, 1, 2], "window": [72, 288]}
    combos, rets = all_param_returns(c, regime_filtered_trend, grid, cost)
    print(f"\nMean Sharpe by gate (cost {cost} bps; all {len(combos)} configs, no cherry-picking):")
    for g, name in GATES.items():
        sh = [sharpe_ratio(r, periods=P) for r, p in zip(rets, combos) if p["gate"] == g]
        print(f"  {name:14s} mean {np.mean(sh):6.2f}   best {max(sh):6.2f}   positive {sum(s > 0 for s in sh)}/{len(sh)}")
    rep = validate_strategy(c, regime_filtered_trend, grid, cost_bps=cost,
                            train=BPD * 30, test=BPD * 7, periods=P)
    print("\n" + format_report(rep))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 180, float(a[1]) if len(a) > 1 else 10.0)
