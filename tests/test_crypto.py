import pandas as pd

from quantlab.crypto import candles_to_frame

MCP_ROWS = [  # shape returned by the Crypto.com MCP tool (newest first)
    {"close": "45006.40", "high": "45033.99", "low": "44940.44", "open": "44940.44",
     "timestamp": "2026-12-18T15:45:00Z", "volume": "3.2518"},
    {"close": "44933.33", "high": "44956.45", "low": "44770.74", "open": "44900.47",
     "timestamp": "2026-12-18T15:40:00Z", "volume": "6.06547"},
]
REST_ROWS = [{"t": 1766072700000, "o": "1", "h": "2", "l": "0.5", "c": "1.5", "v": "10"},
             {"t": 1766072700000, "o": "1", "h": "2", "l": "0.5", "c": "1.6", "v": "11"}]


def test_mcp_shape_sorted_ascending_utc():
    df = candles_to_frame(MCP_ROWS)
    assert df.index.is_monotonic_increasing and str(df.index.tz) == "UTC"
    assert df["close"].iloc[-1] == 45006.40 and len(df) == 2


def test_rest_shape_dedupes_keeping_last():
    df = candles_to_frame(REST_ROWS)
    assert len(df) == 1 and df["close"].iloc[0] == 1.6


def test_fetch_extends_cache_backwards(tmp_path, monkeypatch):
    """Regression: a cache with fewer bars than requested must be extended into the past."""
    import time
    import quantlab.crypto as cr

    step = 300_000
    now = (int(time.time() * 1000) // step) * step - 10 * step
    def bar(i):  # i bars before `now`
        t = now - i * step
        return {"t": t, "o": "1", "h": "1", "l": "1", "c": str(100 + i), "v": "1"}
    # cache already holds bars 0..9 (the newest 10)
    cache = cr.candles_to_frame([bar(i) for i in range(10)])
    cache.to_csv(tmp_path / "X_5m.csv", index_label="time")

    def fake_get(params, retries=4):
        end, n = params["end_ts"], params["count"]
        ts = [t for t in (now - i * step for i in range(10, 40)) if t <= end][:n]
        return {"result": {"data": [{"t": t, "o": "1", "h": "1", "l": "1", "c": "1", "v": "1"} for t in ts]}}

    monkeypatch.setattr(cr, "_get", fake_get)
    monkeypatch.setattr(cr.time, "sleep", lambda s: None)
    df = cr.fetch_candles("X", "5m", n_bars=30, cache_dir=str(tmp_path))
    assert len(df) == 30 and df.index.is_monotonic_increasing
