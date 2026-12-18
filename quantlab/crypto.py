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


def fetch_candles(instrument: str = "BTC_USDT", timeframe: str = "5m", n_bars: int = 17280,
                  cache_dir: str = "data", pause: float = 0.15) -> pd.DataFrame:
    """Page backwards from now (300 bars per request) until ``n_bars`` are collected.

    Results are cached as CSV; re-running only fetches bars newer than the cache.
    Needs outbound access to api.crypto.com.
    """
    step = _BAR_SECONDS[timeframe]
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{instrument}_{timeframe}.csv")
    cached = pd.read_csv(path, index_col="time", parse_dates=True) if os.path.exists(path) else None

    rows: list[dict] = []
    end_ms = int(time.time() * 1000)
    floor_ms = int(cached.index[-1].timestamp() * 1000) if cached is not None else 0
    have = 0
    while have < n_bars and end_ms > floor_ms:
        payload = _get({"instrument_name": instrument, "timeframe": timeframe,
                        "count": 300, "end_ts": end_ms})
        data = payload.get("result", {}).get("data", [])
        if not data:
            break
        rows.extend(data)
        have += len(data)
        oldest = min(int(d["t"]) for d in data)
        if oldest >= end_ms:
            break
        end_ms = oldest - 1
        time.sleep(pause)

    frames = [f for f in (cached, candles_to_frame(rows) if rows else None) if f is not None]
    if not frames:
        raise RuntimeError("no candles returned")
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    # drop the still-forming last bar so no strategy trades on an unfinished candle
    df = df[df.index <= pd.Timestamp.now(tz="UTC") - pd.Timedelta(seconds=step)]
    df.to_csv(path, index_label="time")
    return df.tail(n_bars)
