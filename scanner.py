#!/usr/bin/env python3
"""Live scanner for the VWAP + 5m EMA momentum breakout/pullback strategy.

On every completed 5-minute bar it checks all F&O stocks with the SAME rule code
the backtest uses (backtest/strategy.py) and prints ready-to-place stop orders:
side, trigger (just beyond the level), SL, T1 (1.5R), T2 (2R), MIS qty for ₹1,000 risk.

  python scanner.py                 # scan once on the latest completed bar
  python scanner.py --loop          # rescan every 5 minutes until the 14:45 cutoff
  python scanner.py --asof "2026-12-19 11:30"   # replay a past bar from data/5m (no download)
  python scanner.py --set rvol_min=2 --set min_risk_pct=0.45   # use tweaked rules

Data: Yahoo Finance 5m bars. They can lag the exchange by a little, so check
the level against your broker's chart before placing an order.
"""
import argparse
import os
import time as _time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from backtest import data as D
from backtest.config import Config, apply_overrides
from backtest.engine import prepare
from backtest.strategy import LONG, SHORT, DayCtx, setup_at, circuit_ok, choose_stop
from backtest.universe import load_universe, yahoo_ticker, NIFTY_SYMBOL

BAR = timedelta(minutes=5)


def now_ist():
    return pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)


def fetch_live(symbols, period="15d"):
    """Batch download 5m bars. Returns {SYMBOL: df} incl. the in-progress bar."""
    import yfinance as yf
    tickers = [yahoo_ticker(s) for s in symbols]
    raw = yf.download(tickers, period=period, interval="5m", group_by="ticker", threads=True,
                      progress=False, auto_adjust=False, prepost=False)
    out = {}
    for s, tk in zip(symbols, tickers):
        try:
            df = raw[tk].dropna(how="all")
        except KeyError:
            continue
        if len(df):
            out[s] = D.normalize(df)
    return out


def load_asof(data_dir, symbols, asof):
    out = {}
    for s in symbols:
        df = D.load_symbol(data_dir, s)
        if df is not None:
            df = df[df.index < asof]  # bars that STARTED before asof
            if len(df):
                out[s] = df
    return out


def scan(raw, sectors, cfg, now):
    """Scan the last completed bar. Returns (setups DataFrame, funnel dict, bar time)."""
    live_bar = {}
    done = {}
    for s, df in raw.items():  # split off the in-progress bar
        complete = df[df.index + BAR <= now]
        if len(complete):
            done[s] = complete
        part = df[df.index + BAR > now]
        if len(part):
            live_bar[s] = part.iloc[-1]
    nifty = done.pop(NIFTY_SYMBOL, None)
    stocks = {s: d for s, d in done.items() if s in sectors}
    frames, mkt, sec, src = prepare(stocks, sectors, nifty, cfg)

    bar_time = max(f.index[-1] for f in frames.values())
    today = bar_time.normalize()
    funnel = {k: 0 for k in ("scanned", "rvol", "trend", "nifty", "sector", "extended",
                             "no_level", "level_far", "circuit", "stop", "SETUP")}
    rows = []
    for sym, df in frames.items():
        if df.index[-1] != bar_time or df.index[-1].normalize() != today:
            continue  # stale/halted symbol
        s = int(np.flatnonzero(df["date"].values == today)[0])
        e = len(df)
        ctx = DayCtx(df, s, e, cfg, mkt, sec.get(sym))
        k = e - s - 1
        next_tod = (bar_time + BAR).time()
        if ctx.tod[k] < cfg.first_signal_time or next_tod >= cfg.entry_cutoff:
            continue
        funnel["scanned"] += 1
        best_fail = None
        for side in (LONG, SHORT):
            res = setup_at(ctx, k, side, cfg)
            if isinstance(res, str):
                best_fail = _deeper(best_fail, res)
                continue
            level, trigger = res
            if not circuit_ok(ctx, k, side, trigger, cfg):
                best_fail = _deeper(best_fail, "circuit"); continue
            sl = choose_stop(ctx, k, side, trigger, next_tod, cfg)
            if sl is None:
                best_fail = _deeper(best_fail, "stop"); continue
            risk = abs(trigger - sl)
            qty = min(int(cfg.risk_per_trade // risk), int(cfg.capital * cfg.max_leverage // trigger))
            if qty <= 0:
                best_fail = _deeper(best_fail, "stop"); continue
            lb = live_bar.get(sym)
            ltp = float(lb["close"]) if lb is not None else float(ctx.c[k])
            hit = lb is not None and ((side == LONG and lb["high"] >= trigger) or
                                      (side == SHORT and lb["low"] <= trigger))
            best_fail = "SETUP"
            rows.append({
                "symbol": sym, "sector": sectors.get(sym, ""),
                "side": "BUY" if side == LONG else "SELL",
                "ltp": round(ltp, 2), "level": round(float(level), 2), "trigger": trigger,
                "stop": sl, "t1": round(trigger + side * cfg.t1_r * risk, 2),
                "t2": round(trigger + side * cfg.t2_r * risk, 2),
                "risk_%": round(risk / trigger * 100, 2), "qty": qty,
                "notional": round(qty * trigger), "risk_rs": round(qty * risk),
                "rvol": round(float(ctx.rvol[k]), 2),
                "vwap": round(float(ctx.vwap[k]), 2),
                "status": "TRIGGERED" if hit else "PENDING",
            })
        if best_fail:
            funnel[best_fail] += 1
    setups = pd.DataFrame(rows)
    if len(setups):
        setups = setups.sort_values("rvol", ascending=False).reset_index(drop=True)
    tone = {1: "BULLISH", -1: "BEARISH", 0: "NEUTRAL"}.get(int(mkt.get(bar_time, 0)), "NEUTRAL")
    return setups, funnel, bar_time, f"{tone} ({src})"


_ORDER = ["rvol", "trend", "nifty", "sector", "extended", "no_level", "level_far", "circuit",
          "stop", "SETUP"]


def _deeper(a, b):
    """Keep whichever failure got further down the filter chain (for the funnel)."""
    if a is None:
        return b
    return a if _ORDER.index(a) >= _ORDER.index(b) else b


def report(setups, funnel, bar_time, tone, out_dir):
    print("\n" + "=" * 100)
    print(f"Bar {bar_time:%d-%b %H:%M}-{(bar_time + BAR):%H:%M} IST  |  market tone: {tone}")
    f = funnel
    print(f"Scanned {f['scanned']} | stopped at -> rvol {f['rvol']}, trend {f['trend']}, "
          f"nifty {f['nifty']}, sector {f['sector']}, extended {f['extended']}, "
          f"no level {f['no_level']}, level too far {f['level_far']}, circuit {f['circuit']}, "
          f"SL out of band {f['stop']}  ->  SETUPS {f['SETUP']}")
    if setups.empty:
        print("No clean setup on this bar. Skip, don't force it.")
        return
    cols = ["symbol", "side", "ltp", "trigger", "stop", "t1", "t2", "risk_%", "qty",
            "notional", "rvol", "sector", "status"]
    print(setups[cols].to_string(index=False))
    print("BUY = buy-stop just ABOVE the level, SELL = sell-stop just BELOW it. Valid for the next "
          "5m bar only; cancel if it does not trigger. TRIGGERED = the live bar already crossed it.")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{bar_time:%Y-%m-%d}.csv")
    setups.assign(bar_time=bar_time).to_csv(path, mode="a", header=not os.path.exists(path),
                                            index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop", action="store_true", help="rescan after every 5m bar until cutoff")
    ap.add_argument("--asof", help='replay from cached data/5m, e.g. "2026-12-19 11:30"')
    ap.add_argument("--data-dir", default="data/5m")
    ap.add_argument("--symbols-file")
    ap.add_argument("--out", default="results/scanner")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    cfg = apply_overrides(Config(), args.set)
    sectors = load_universe(args.symbols_file)
    symbols = [NIFTY_SYMBOL] + list(sectors)

    if args.asof:
        now = pd.Timestamp(args.asof)
        raw = load_asof(args.data_dir, symbols, now)
        report(*scan(raw, sectors, cfg, now), args.out)
        return

    while True:
        now = now_ist()
        cutoff = datetime.combine(now.date(), cfg.entry_cutoff)
        if args.loop and now >= cutoff:
            print(f"{now:%H:%M} IST: past the {cfg.entry_cutoff:%H:%M} entry cutoff. No new entries today.")
            return
        print(f"{now:%H:%M:%S} IST: downloading {len(symbols)} symbols...", flush=True)
        raw = fetch_live(symbols)
        if not raw:
            print("No data received.")
        else:
            report(*scan(raw, sectors, cfg, now), args.out)
        if not args.loop:
            return
        nxt = now.floor("5min") + BAR + pd.Timedelta(seconds=20)  # let the bar settle on Yahoo
        _time.sleep(max(5, (nxt - now_ist()).total_seconds()))


if __name__ == "__main__":
    main()
