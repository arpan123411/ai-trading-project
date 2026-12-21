"""5-minute OHLCV data: download, cache, load.

Cache layout: data/5m/<SYMBOL>.csv with columns
    datetime,open,high,low,close,volume
datetime in IST (Asia/Kolkata), bar START time (09:15, 09:20, ... 15:25).

Any 5m source works (Kite/Upstox/Dhan/TrueData exports, etc.) as long as it is
saved in that format. Yahoo Finance only serves the last ~60 days of 5m bars.
"""
import os
import time as _time

import numpy as np
import pandas as pd

from .universe import yahoo_ticker

IST = "Asia/Kolkata"
COLS = ["open", "high", "low", "close", "volume"]


def _path(data_dir, sym):
    return os.path.join(data_dir, f"{sym.replace('^', 'IDX_')}.csv")


def normalize(df):
    """Clean a raw frame into IST-indexed regular-session 5m bars."""
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    if "datetime" in df.columns:
        df = df.set_index("datetime")
    idx = pd.to_datetime(df.index)
    if idx.tz is None:
        idx = idx.tz_localize(IST)
    else:
        idx = idx.tz_convert(IST)
    df.index = idx.tz_localize(None)
    df.index.name = "datetime"
    df = df[COLS].astype(float)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    t = df.index.time
    df = df[(t >= pd.Timestamp("09:15").time()) & (t <= pd.Timestamp("15:25").time())]
    return df.dropna(subset=["open", "high", "low", "close"])


def save(df, data_dir, sym):
    os.makedirs(data_dir, exist_ok=True)
    path = _path(data_dir, sym)
    if os.path.exists(path):  # merge with existing cache so history accumulates
        df = pd.concat([load_symbol(data_dir, sym), df])
        df = df[~df.index.duplicated(keep="last")].sort_index()
    df.to_csv(path)


def load_symbol(data_dir, sym):
    path = _path(data_dir, sym)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, parse_dates=["datetime"]).set_index("datetime")
    return df[COLS].astype(float)


def load_all(data_dir, symbols):
    out = {}
    for s in symbols:
        df = load_symbol(data_dir, s)
        if df is not None and len(df):
            out[s] = df
    return out


def download_yahoo(symbols, data_dir, period="60d", interval="5m", pause=0.3):
    import yfinance as yf
    ok, failed = [], []
    for i, sym in enumerate(symbols, 1):
        try:
            raw = yf.Ticker(yahoo_ticker(sym)).history(period=period, interval=interval,
                                                       auto_adjust=False, prepost=False)
            if raw is None or raw.empty:
                failed.append(sym)
                continue
            save(normalize(raw), data_dir, sym)
            ok.append(sym)
        except Exception as exc:  # noqa: BLE001 - keep going on bad symbols
            failed.append(f"{sym} ({exc.__class__.__name__})")
        if i % 20 == 0:
            print(f"  {i}/{len(symbols)} downloaded")
        _time.sleep(pause)
    return ok, failed


def make_synthetic(symbols, data_dir, days=40, seed=7):
    """Random-walk intraday data with trending days, for testing the pipeline only."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-09-01", periods=days)
    times = pd.date_range("09:15", "15:25", freq="5min").time
    u = np.linspace(-1, 1, len(times))
    vol_shape = 1.0 + 1.5 * u ** 2  # U-shaped intraday volume
    market = rng.normal(0, 0.004, size=days)
    for sym in symbols:
        price = rng.uniform(100, 3000)
        rows = []
        for d, mkt in zip(dates, market):
            drift = (mkt + rng.normal(0, 0.004)) / len(times)
            vol_level = rng.lognormal(11, 0.4)
            price *= 1 + rng.normal(0, 0.006)  # overnight gap
            for t, vs in zip(times, vol_shape):
                o = price
                c = o * (1 + drift + rng.normal(0, 0.0022))
                h = max(o, c) * (1 + abs(rng.normal(0, 0.0009)))
                l = min(o, c) * (1 - abs(rng.normal(0, 0.0009)))
                v = vol_level * vs * rng.lognormal(0, 0.3)
                rows.append((pd.Timestamp.combine(d, t), o, h, l, c, v))
                price = c
        df = pd.DataFrame(rows, columns=["datetime"] + COLS).set_index("datetime")
        for c in ["open", "high", "low", "close"]:
            df[c] = (df[c] / 0.05).round() * 0.05
        df["high"] = df[["open", "high", "close"]].max(axis=1)
        df["low"] = df[["open", "low", "close"]].min(axis=1)
        os.makedirs(data_dir, exist_ok=True)
        df.to_csv(_path(data_dir, sym))
