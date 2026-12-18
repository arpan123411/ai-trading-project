"""Validate trend-following on real BTC_USDT 5-minute candles.

    python scripts/run_btc.py [days=60] [cost_bps=10]

Needs outbound access to api.crypto.com. Candles are cached under data/.
cost_bps is charged per unit of turnover; 10 is a deliberately conservative
guess for a retail taker (fee + spread), not a quoted exchange fee. Check yours.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from quantlab import (detect_regimes, fit_garch11, format_report, sma_crossover,  # noqa: E402
                      validate_strategy, volatility_clustering_test)
from quantlab.crypto import fetch_candles  # noqa: E402

BARS_PER_DAY = 288
PERIODS = BARS_PER_DAY * 365  # crypto trades 24/7


def main(days: int = 60, cost_bps: float = 10.0):
    df = fetch_candles("BTC_USDT", "5m", n_bars=days * BARS_PER_DAY)
    close = df["close"]
    print(f"{len(close)} bars  {close.index[0]} -> {close.index[-1]}  "
          f"({len(close) / BARS_PER_DAY:.1f} days), buy&hold {close.iloc[-1] / close.iloc[0] - 1:+.1%}")
    gaps = (close.index.to_series().diff().dropna() > np.timedelta64(10, "m")).sum()
    print(f"gaps > 10 min: {gaps}")

    ret = close.pct_change().dropna()
    print("\n--- Volatility clustering / GARCH ---")
    t = volatility_clustering_test(ret, lags=20)
    print(f"Ljung-Box p: returns {t['returns']['p_value']:.3g}, squared {t['squared_returns']['p_value']:.3g}")
    g = fit_garch11(ret.to_numpy())
    print(f"GARCH(1,1) alpha={g['alpha']:.3f} beta={g['beta']:.3f} persistence={g['persistence']:.3f}")

    print("\n--- Regimes (HMM, analysis only) ---")
    reg = detect_regimes(ret, k=2)
    print(reg["summary"].to_string())
    print("expected regime duration (bars):", np.round(reg["expected_duration_bars"], 0))

    print(f"\n--- Trend-following validation, cost {cost_bps} bps ---")
    grid = {"fast": [6, 12, 24, 48], "slow": [72, 144, 288, 576]}
    rep = validate_strategy(close, sma_crossover, grid, cost_bps=cost_bps,
                            train=BARS_PER_DAY * 20, test=BARS_PER_DAY * 5, periods=PERIODS)
    print(format_report(rep))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 60, float(a[1]) if len(a) > 1 else 10.0)
