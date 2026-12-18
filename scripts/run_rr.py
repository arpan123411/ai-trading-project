"""Risk 1% of equity per trade for a 1.5R target, on BTC (daily and 5-minute).

    python scripts/run_rr.py [cost_bps=10] [null_seeds=100]

Pre-committed (4 trials per timeframe): entry {SMA crossover, Donchian breakout} x stop {1, 2} x ATR(14).
Fixed: reward:risk 1.5, one trade at a time, fill at next bar's open, stop assumed first if both hit.
Baseline: random-direction entries with the same stops/targets/costs (the 'bracket alone' null).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantlab.hypothesis import mean_return_ttest  # noqa: E402
from quantlab.rr import atr, r_stats, simulate_account, simulate_brackets  # noqa: E402

RR, RISK = 1.5, 0.01


def signals(df, kind, fast, slow, n):
    c = df["close"]
    if kind == "sma":
        f, s = c.rolling(fast).mean(), c.rolling(slow).mean()
        up, dn = (f > s) & (f.shift(1) <= s.shift(1)), (f < s) & (f.shift(1) >= s.shift(1))
    else:
        up = c > df["high"].rolling(n).max().shift(1)
        dn = c < df["low"].rolling(n).min().shift(1)
    return pd.Series(np.where(up, 1.0, np.where(dn, -1.0, 0.0)), index=df.index)


def run(name, df, p, cost, seeds):
    a = atr(df["high"], df["low"], df["close"], 14)
    print(f"\n{'=' * 78}\n{name}: {len(df)} bars {df.index[0]:%Y-%m-%d} -> {df.index[-1]:%Y-%m-%d}, cost {cost} bps/side\n{'=' * 78}")
    rows, trades_by = [], {}
    for kind in ("sma", "donchian"):
        for k in (1, 2):
            sig = signals(df, kind, p["fast"], p["slow"], p["n"])
            t = simulate_brackets(df, sig, k * a, RR, p["max_hold"], cost)
            s = r_stats(t, RR)
            null = []
            for sd in range(seeds):
                d = pd.Series(np.random.default_rng(sd).choice([-1.0, 1.0], len(df)), index=df.index)
                nt = simulate_brackets(df, d, k * a, RR, p["max_hold"], cost)
                null.append(r_stats(nt, RR)["expectancy_gross_R"])
            null = np.array(null)
            s["null_pct"] = float(np.mean(null < s["expectancy_gross_R"])) if s["n"] else np.nan
            s["p"] = mean_return_ttest(t["R"])["p_value"] if s["n"] > 3 else 1.0
            s.update(kind=kind, k=k, null_mean=float(null.mean()))
            rows.append(s)
            trades_by[(kind, k)] = t
    print(f"{'entry':9}{'stop':>6}{'trades':>7}{'win%':>7}{'need%(gross)':>13}{'need%(net)':>11}{'E[R] gross':>11}{'E[R] net':>9}"
          f"{'costR':>7}{'t':>6}{'stop%':>7}{'lev':>6}{'vs null':>9}")
    for s in rows:
        lev = RISK / s["median_stop_pct"]
        print(f"{s['kind']:9}{str(s['k']) + 'xATR':>6}{s['n']:>7}{s['win_rate']:>7.1%}{s['breakeven_win_rate_gross']:>13.1%}"
              f"{s['breakeven_win_rate_net']:>11.1%}{s['expectancy_gross_R']:>+11.3f}{s['expectancy_R']:>+9.3f}"
              f"{s['avg_cost_R']:>7.2f}{s['t_stat']:>6.1f}{s['median_stop_pct']:>7.2%}{lev:>5.1f}x{s['null_pct']:>8.0%}")
    best = max(rows, key=lambda s: s["expectancy_R"])
    bonf = min(1.0, best["p"] * len(rows))
    print(f"\nBest net expectancy: {best['kind']} {best['k']}xATR  E[R]={best['expectancy_R']:+.3f}  "
          f"p={best['p']:.3f}  Bonferroni p (x{len(rows)})={bonf:.3f}")
    t = trades_by[(best["kind"], best["k"])]
    h = len(t) // 2
    print(f"  first-half E[R] {t['R'].iloc[:h].mean():+.3f}, second-half {t['R'].iloc[h:].mean():+.3f}")
    sim = simulate_account(t["R"].to_numpy(), RISK, n_sims=4000)
    print(f"  Account at {RISK:.0%} risk/trade over {sim['n_trades']} trades (bootstrap): median {sim['final_median']:+.1%}, "
          f"5th pct {sim['final_p5']:+.1%}, P(loss) {sim['prob_loss']:.0%}, median max DD {sim['median_max_dd']:.1%}")
    print(f"  Win = +{RR * RISK:.1%} of equity gross, loss = -{RISK:.0%}. 'null' column: share of 'random entries, same brackets' "
          f"runs that this signal's gross E[R] beats.")


def main(cost=10.0, seeds=100):
    d = pd.read_csv("data/BTC_USDT_1D.csv", index_col="time", parse_dates=True)
    run("BTC daily", d, {"fast": 20, "slow": 50, "n": 20, "max_hold": 20}, cost, seeds)
    m = pd.read_csv("data/BTC_USDT_5m.csv", index_col="time", parse_dates=True).tail(180 * 288)
    run("BTC 5-minute", m, {"fast": 24, "slow": 144, "n": 288, "max_hold": 288}, cost, seeds)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(float(a[0]) if a else 10.0, int(a[1]) if len(a) > 1 else 100)
