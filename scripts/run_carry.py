"""Funding-rate carry (long spot + short perp) on Crypto.com: BTC, ETH, SOL.

    python scripts/run_carry.py [cost_bps=10] [cash_yield=0.04]

Pre-committed (6 trials): {BTC, ETH, SOL} x {always on, on only when trailing-7d funding > 5%/yr}.
Primary: BTC always on. Funding value treated as a per-HOUR fraction of notional (upper bound).
Returns are shown per unit of notional and on capital with the perp leg margined at 3x.
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantlab import format_report, max_drawdown, sharpe_ratio  # noqa: E402
from quantlab.carry import carry_returns, daily_funding, funding_signal  # noqa: E402
from quantlab.metrics import annualised_return  # noqa: E402
from quantlab.validate import validate_returns  # noqa: E402

P = 365
LEV = 3.0
ASSETS = {"BTC": ("BTC_USD", "BTCUSD-PERP"), "ETH": ("ETH_USD", "ETHUSD-PERP"), "SOL": ("SOL_USD", "SOLUSD-PERP")}


def load(sym):
    return pd.read_csv(f"data/{sym}_1D.csv", index_col="time", parse_dates=True)


def build(spot, perp, fund, start, cost, cash):
    """Return (combos, on-capital return series, primary-variant components) for one cash yield.
    The cash a flat strategy earns MUST equal the hurdle it is judged against, so this is rebuilt per cash level."""
    combos, rets, comp_primary = [], [], None
    for a in ASSETS:
        sig_full = funding_signal(fund[a], 7, 0.05)            # warm-up uses pre-window data (causal)
        for mode in ("always", "filter5%"):
            sig = None if mode == "always" else sig_full
            # slice to the common window so each strategy pays its entry cost inside it
            r, comp = carry_returns(spot[a].loc[start:], perp[a]["close"].loc[start:], fund[a].loc[start:],
                                    sig, cost, return_components=True, cash_yield=cash)
            # on-capital basis: perp leg margined at LEV, so capital = notional * (1 + 1/LEV); flat capital earns cash
            held = (pd.Series(1.0, index=r.index) if sig is None else sig.reindex(r.index).fillna(0.0)).shift(1).fillna(0.0)
            r_cap = (r - (1 - held) * cash / P) / (1 + 1 / LEV) + (1 - held) * cash / P
            combos.append({"asset": a, "mode": mode})
            rets.append(r_cap)
            if (a, mode) == ("BTC", "always"):
                comp_primary = comp
    idx = rets[0].index
    for r in rets:
        idx = idx.intersection(r.index)
    return combos, [r.loc[idx] for r in rets], comp_primary.loc[idx]


def main(cost=10.0, cash=0.04):
    spot, perp, fund = {}, {}, {}
    for a, (sy, py) in ASSETS.items():
        spot[a], perp[a] = load(sy)["close"], load(py)
        fund[a] = daily_funding(pd.read_csv(f"data/{py}_funding.csv", index_col="time", parse_dates=True)["rate"])
    start = max(max(spot[a].index[0], perp[a].index[0], fund[a].index[0]) for a in ASSETS)

    combos, rets, comp = build(spot, perp, fund, start, cost, cash)
    idx = rets[0].index
    print(f"{len(idx)} days {idx[0]:%Y-%m-%d} -> {idx[-1]:%Y-%m-%d}; cost {cost} bps/leg/side; perp margin {LEV:.0f}x; "
          f"cash alternative {cash:.0%}/yr\n")
    print("All 6 variants, return ON CAPITAL (spot + 1/3 perp margin; flat periods earn cash):")
    print(f"  {'asset':4} {'mode':9} {'ann.return':>11} {'excess vs cash':>15} {'vol':>6} {'Sharpe(excess)':>15} {'maxDD':>7}")
    for c, r in zip(combos, rets):
        ar = annualised_return(r, P)
        tag = " *primary*" if c == {"asset": "BTC", "mode": "always"} else ""
        print(f"  {c['asset']:4} {c['mode']:9} {ar:>11.2%} {ar - cash:>+15.2%} {r.std() * np.sqrt(P):>6.1%} "
              f"{sharpe_ratio(r, rf=cash, periods=P):>15.2f} {max_drawdown(r):>7.2%}{tag}")

    cp = comp.sum()
    print("\nPrimary (BTC always-on) cumulative P&L per unit of hedged notional:")
    print(f"  funding {cp['funding']:+.2%}   price/basis {cp['basis_price']:+.2%}   entry cost {cp['cost']:+.2%}")
    by_year = rets[0].groupby(rets[0].index.year).sum()
    print("  return on capital by year: " + ", ".join(f"{y}: {v:+.2%}" for y, v in by_year.items()))

    print("\nLiquidation stress on the short perp leg (worst 1-day rally, prior close to day's high):")
    for a in ASSETS:
        up = (perp[a]["high"] / perp[a]["close"].shift(1) - 1).loc[idx[0]:].max()
        print(f"  {a}: +{up:.1%}   ({LEV:.0f}x short liquidates near +{100 / LEV * 0.9:.0f}% unless margin is topped up)")

    mkt = spot["BTC"].pct_change()
    print("\nDoes the verdict depend on the cash hurdle? (same 6 trials; cash yield rebuilt for each row)")
    for rf in (0.0, 0.02, 0.04):
        cb, rb, _ = build(spot, perp, fund, start, cost, rf)
        rep = validate_returns(cb, rb, market_returns=mkt.reindex(rb[0].index), train=365, test=90,
                               periods=P, rf_annual=rf)
        best_r = rb[cb.index(rep["best_params"])]
        print(f"  cash {rf:>4.0%}: best {rep['best_params']} earns {annualised_return(best_r, P):.2%}/yr on capital  "
              f"DSR {rep['deflated_sharpe']['dsr']:.3f}  OOS Sharpe {rep['out_of_sample']['out_of_sample']:5.2f}  "
              f"VERDICT {rep['verdict']}")

    rep = validate_returns(combos, rets, market_returns=mkt.reindex(idx), train=365, test=90, periods=P, rf_annual=cash)
    print(f"\n--- Full report at cash = {cash:.0%} ---\n" + format_report(rep))
    h = len(idx) // 2
    r = rets[combos.index(rep["best_params"])]
    print(f"\nBest {rep['best_params']}: ann. return first half {annualised_return(r.iloc[:h], P):.2%}, "
          f"second half {annualised_return(r.iloc[h:], P):.2%}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(float(a[0]) if a else 10.0, float(a[1]) if len(a) > 1 else 0.04)
