# AI trading project

Backtester for an intraday **VWAP + 5m EMA momentum breakout/pullback** strategy on NSE F&O stocks.

```bash
pip install -r requirements.txt
python fetch_data.py                    # last ~60 days of 5m bars from Yahoo -> data/5m/
python run_backtest.py --sensitivity    # results/trades.csv + results/summary.json
python run_backtest.py --set rvol_min=2 --set exit_mode=t2   # tweak any rule in backtest/config.py
```

## Live scanner

```bash
python scanner.py --loop      # during market hours: rescans after every 5m bar until 14:45 IST
python scanner.py             # one scan of the latest completed bar
python scanner.py --asof "2026-12-18 11:05"   # replay a past bar from data/5m
python scanner.py --set rvol_min=2 --set min_risk_pct=0.45   # tweaked rules
```

Each scan prints ready orders (side, trigger, SL, T1, T2, qty for ₹1,000 risk) and a filter funnel.
Hits are logged to `results/scanner/<date>.csv`. Yahoo 5m data can lag slightly, so confirm the level on your broker chart.

Rules and how each is coded: `backtest/config.py`. Latest results: `BACKTEST_RESULTS.md`.
Use your own 5m data (broker export) by saving `data/5m/<SYMBOL>.csv` with
`datetime,open,high,low,close,volume` (IST, bar start time).
