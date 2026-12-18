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
