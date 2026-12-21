#!/usr/bin/env python3
"""Download 5-minute bars for the F&O universe + Nifty 50 from Yahoo Finance.

Yahoo keeps only ~60 days of 5m history. Re-running later appends to the cache
in data/5m/, so the history grows over time. For longer backtests, export 5m
data from your broker (Kite/Upstox/Dhan) into the same CSV format.
"""
import argparse

from backtest import data as D
from backtest.universe import load_universe, NIFTY_SYMBOL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/5m")
    ap.add_argument("--symbols-file")
    ap.add_argument("--period", default="60d")
    args = ap.parse_args()
    syms = [NIFTY_SYMBOL] + list(load_universe(args.symbols_file))
    print(f"Downloading {len(syms)} symbols ({args.period}, 5m)...")
    ok, failed = D.download_yahoo(syms, args.data_dir, period=args.period)
    print(f"OK: {len(ok)}  failed: {len(failed)}")
    if failed:
        print("Failed:", ", ".join(failed))


if __name__ == "__main__":
    main()
