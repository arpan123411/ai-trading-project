"""Fetch and cache OHLCV candles from the Crypto.com Exchange public REST API."""
from __future__ import annotations

import json
import os
import time
import urllib.parse
import urllib.request

import pandas as pd

BASE = "https://api.crypto.com/exchange/v1/public/get-candlestick"
_BAR_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "30m": 1800, "1h": 3600, "4h": 14400, "1D": 86400}


def candles_to_frame(rows: list[dict]) -> pd.DataFrame:
    """Convert API candle dicts to a UTC-indexed, ascending, de-duplicated OHLCV frame.

    Accepts both the REST shape (``t`` epoch-ms, ``o/h/l/c/v``) and the MCP
    tool shape (ISO ``timestamp``, ``open/high/low/close/volume`` as strings).
    """
    recs = []
    for c in rows:
        ts = pd.Timestamp(c["t"], unit="ms", tz="UTC") if "t" in c else pd.Timestamp(c["timestamp"])
        get = lambda a, b: float(c[a] if a in c else c[b])  # noqa: E731
        recs.append((ts, get("o", "open"), get("h", "high"), get("l", "low"),
                     get("c", "close"), get("v", "volume")))
    df = pd.DataFrame(recs, columns=["time", "open", "high", "low", "close", "volume"]).set_index("time")
    return df[~df.index.duplicated(keep="last")].sort_index()


def _get(params: dict, retries: int = 4) -> dict:
    url = f"{BASE}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=20) as resp:
                return json.load(resp)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _page(instrument: str, timeframe: str, end_ms: int, floor_ms: int, max_bars: int,
          pause: float) -> list[dict]:
    """Page backwards from ``end_ms`` (300 bars/request) down to ``floor_ms`` or ``max_bars``."""
    rows: list[dict] = []
    while len(rows) < max_bars and end_ms > floor_ms:
        payload = _get({"instrument_name": instrument, "timeframe": timeframe,
                        "count": 300, "end_ts": end_ms})
        data = payload.get("result", {}).get("data", [])
        if not data:
            break
        rows.extend(data)
        oldest = min(int(d["t"]) for d in data)
        if oldest >= end_ms:
            break
        end_ms = oldest - 1
        time.sleep(pause)
    return rows


def fetch_candles(instrument: str = "BTC_USDT", timeframe: str = "5m", n_bars: int = 17280,
                  cache_dir: str = "data", pause: float = 0.15) -> pd.DataFrame:
    """Return the latest ``n_bars`` candles, using a CSV cache under ``cache_dir``.

    Fetches whatever the cache lacks: newer bars (cache end -> now) and, if the
    cache holds fewer than ``n_bars``, older bars (before the cache start).
    Needs outbound access to api.crypto.com.
    """
    step = _BAR_SECONDS[timeframe]
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{instrument}_{timeframe}.csv")
    cached = pd.read_csv(path, index_col="time", parse_dates=True) if os.path.exists(path) else None

    now_ms = int(time.time() * 1000)
    rows: list[dict] = []
    if cached is None:
        rows += _page(instrument, timeframe, now_ms, 0, n_bars, pause)
    else:
        newest = int(cached.index[-1].timestamp() * 1000)
        oldest = int(cached.index[0].timestamp() * 1000)
        rows += _page(instrument, timeframe, now_ms, newest, 10 ** 9, pause)
        if len(cached) < n_bars:
            rows += _page(instrument, timeframe, oldest - 1, 0, n_bars - len(cached), pause)

    frames = [f for f in (cached, candles_to_frame(rows) if rows else None) if f is not None]
    if not frames:
        raise RuntimeError("no candles returned")
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    # drop the still-forming last bar so no strategy trades on an unfinished candle
    df = df[df.index <= pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=step)]
    df.to_csv(path, index_label="time")
    return df.tail(n_bars)


def list_usdt_spot() -> list[str]:
    """Instrument names of all USDT-quoted spot pairs (e.g. 'BTC_USDT')."""
    url = "https://api.crypto.com/exchange/v1/public/get-instruments"
    with urllib.request.urlopen(url, timeout=20) as resp:
        data = json.load(resp)["result"]["data"]
    return sorted(i["symbol"] for i in data
                  if i.get("quote_ccy") == "USDT" and i.get("inst_type") == "CCY_PAIR" and i.get("tradable", True))


def load_universe(timeframe: str = "1D", n_bars: int = 4000, cache_dir: str = "data",
                  symbols: list[str] | None = None, verbose: bool = True) -> dict[str, pd.DataFrame]:
    """Fetch (and cache) OHLCV for many symbols. Failures are skipped, not fatal."""
    out: dict[str, pd.DataFrame] = {}
    for i, sym in enumerate(symbols or list_usdt_spot()):
        try:
            df = fetch_candles(sym, timeframe, n_bars=n_bars, cache_dir=cache_dir)
            if len(df):
                out[sym] = df
        except Exception as exc:  # noqa: BLE001
            if verbose:
                print(f"  skip {sym}: {type(exc).__name__}")
        if verbose and (i + 1) % 10 == 0:
            print(f"  fetched {i + 1} symbols", flush=True)
    return out


_VAL_URL = "https://api.crypto.com/exchange/v1/public/get-valuations"


def fetch_funding(instrument: str = "BTCUSD-PERP", cache_dir: str = "data", pause: float = 0.05,
                  max_pages: int = 400) -> pd.Series:
    """Hourly funding-rate history for a perpetual (fraction of notional per hour; > 0 means
    longs pay shorts). Pages backwards 300 points at a time; cached as CSV, incremental."""
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{instrument}_funding.csv")
    cached = pd.read_csv(path, index_col="time", parse_dates=True)["rate"] if os.path.exists(path) else None
    floor_ms = int(cached.index[-1].timestamp() * 1000) if cached is not None else 0

    rows: list[tuple[int, float]] = []
    end_ms = int(time.time() * 1000)
    for _ in range(max_pages):
        if end_ms <= floor_ms:
            break
        url = f"{_VAL_URL}?{urllib.parse.urlencode({'instrument_name': instrument, 'valuation_type': 'funding_hist', 'count': 300, 'end_ts': end_ms})}"
        data = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=25) as resp:
                    data = json.load(resp)["result"]["data"]
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        if not data:
            break
        rows += [(int(d["t"]), float(d["v"])) for d in data]
        oldest = min(int(d["t"]) for d in data)
        if oldest >= end_ms:
            break
        end_ms = oldest - 1
        time.sleep(pause)

    new = pd.Series({pd.Timestamp(t, unit="ms", tz="UTC"): v for t, v in rows}, name="rate", dtype=float)
    s = pd.concat([x for x in (cached, new) if x is not None and len(x)])
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.to_frame("rate").to_csv(path, index_label="time")
    return s
