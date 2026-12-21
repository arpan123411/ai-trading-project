#!/usr/bin/env python3
"""Backtest the VWAP + 5m EMA momentum breakout/pullback strategy on NSE F&O stocks.

Examples
  python fetch_data.py                         # download last ~60 days of 5m bars (Yahoo)
  python run_backtest.py                       # backtest with the rules as written
  python run_backtest.py --set t2_r=3 --set rvol_min=2
  python run_backtest.py --sensitivity         # also run common rule variants side by side
  python run_backtest.py --synthetic           # pipeline test on random data (NOT a real result)
"""
import argparse
import json
import os
import sys

import pandas as pd

from backtest.config import Config, apply_overrides
from backtest import data as D
from backtest.engine import prepare, candidates, select, stats, breakdown
from backtest.universe import load_universe, NIFTY_SYMBOL

VARIANTS = {
    "As written": {},
    "All out at T1 (1.5R)": {"exit_mode": "t1"},
    "All out at T2 (2R)": {"exit_mode": "t2"},
    "Split, no move to BE": {"move_sl_to_be_after_t1": False},
    "T1 2R / T2 3R": {"t1_r": 2.0, "t2_r": 3.0},
    "RVOL >= 2.0": {"rvol_min": 2.0},
    "RVOL >= 1.2": {"rvol_min": 1.2},
    "No sector filter": {"use_sector_filter": False},
    "No Nifty filter": {"use_nifty_filter": False},
    "Cutoff 13:30": {"entry_cutoff": "13:30"},
    "Longs only": {"_side": "BUY"},
    "Shorts only": {"_side": "SELL"},
}


def run(raw, sectors, nifty, cfg, side=None):
    frames, mkt, sec, src = prepare(raw, sectors, nifty, cfg)
    cands = candidates(frames, mkt, sec, cfg)
    if side and not cands.empty:
        cands = cands[cands.side == side]
    trades = select(cands, cfg)
    days = sorted({d for f in frames.values() for d in f["date"].unique()})
    # first rvol_lookback days cannot trade (no RVOL baseline): exclude from day count
    days = pd.DatetimeIndex(days)
    first_tradeable = min((f.dropna(subset=["rvol"]).index.min() for f in frames.values()
                           if f["rvol"].notna().any()), default=None)
    if first_tradeable is not None:
        days = days[days >= first_tradeable.normalize()]
    return trades, cands, stats(trades, cfg, days), src, days


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/5m")
    ap.add_argument("--symbols-file")
    ap.add_argument("--out", default="results")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    args = ap.parse_args()

    sectors = load_universe(args.symbols_file)
    if args.synthetic:
        args.data_dir = "data/synthetic"
        if not os.path.exists(args.data_dir):
            D.make_synthetic(list(sectors)[:60], args.data_dir)
    raw = D.load_all(args.data_dir, list(sectors))
    if not raw:
        sys.exit(f"No data in {args.data_dir}. Run fetch_data.py first (or --synthetic).")
    nifty = D.load_symbol(args.data_dir, NIFTY_SYMBOL)
    sectors = {s: sectors[s] for s in raw}
    span = (min(df.index.min() for df in raw.values()), max(df.index.max() for df in raw.values()))
    print(f"Loaded {len(raw)} symbols, {span[0]:%d-%b-%Y} -> {span[1]:%d-%b-%Y}")

    cfg = apply_overrides(Config(), args.set)
    trades, cands, st, src, days = run(raw, sectors, nifty, cfg)
    os.makedirs(args.out, exist_ok=True)
    trades.to_csv(os.path.join(args.out, "trades.csv"), index=False)
    print(f"Market tone source: {src}")
    print(f"Candidate triggers: {len(cands)}  ->  trades taken: {len(trades)}")
    for k, v in st.items():
        print(f"  {k:22s} {v:,.2f}" if isinstance(v, float) else f"  {k:22s} {v}")

    summary = {"config": cfg.to_dict(), "stats": st, "market_tone_source": src,
               "symbols": len(raw), "start": str(span[0]), "end": str(span[1]),
               "synthetic": args.synthetic}
    if not trades.empty:
        summary["by_side"] = breakdown(trades, "side").reset_index().to_dict("records")
        summary["by_exit"] = breakdown(trades, "exit_reason").reset_index().to_dict("records")
        tr = trades.assign(hour=trades.entry_time.dt.strftime("%H:00"),
                           sector=trades.symbol.map(sectors))
        summary["by_hour"] = breakdown(tr, "hour").sort_index().reset_index().to_dict("records")
        summary["by_sector"] = breakdown(tr, "sector").reset_index().to_dict("records")
        summary["top_symbols"] = breakdown(tr, "symbol").head(10).reset_index().to_dict("records")
        summary["bottom_symbols"] = breakdown(tr, "symbol").tail(10).reset_index().to_dict("records")
        daily = trades.groupby("date").net_pnl.sum().reindex(days, fill_value=0.0)
        summary["equity"] = [[d.strftime("%Y-%m-%d"), float(cfg.capital + v)]
                             for d, v in daily.cumsum().items()]

    if args.sensitivity:
        rows = []
        for name, ov in VARIANTS.items():
            ov = dict(ov)
            side = ov.pop("_side", None)
            vcfg = apply_overrides(Config(), args.set + [f"{k}={v}" for k, v in ov.items()])
            _, _, vst, _, _ = run(raw, sectors, nifty, vcfg, side)
            rows.append({"variant": name, **{k: vst.get(k) for k in (
                "trades", "win_rate", "avg_r_net", "profit_factor", "net_pnl", "max_drawdown")}})
            print(f"  [{name}] trades={vst.get('trades')} net={vst.get('net_pnl', 0):,.0f}")
        summary["sensitivity"] = rows

    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(f"Wrote {args.out}/trades.csv and {args.out}/summary.json")


if __name__ == "__main__":
    main()
