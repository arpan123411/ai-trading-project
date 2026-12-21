# AI trading project

Backtester for an intraday **VWAP + 5m EMA momentum breakout/pullback** strategy on NSE F&O stocks.

```bash
pip install -r requirements.txt
python fetch_data.py                    # last ~60 days of 5m bars from Yahoo -> data/5m/
python run_backtest.py --sensitivity    # results/trades.csv + results/summary.json
python run_backtest.py --set rvol_min=2 --set exit_mode=t2   # tweak any rule in backtest/config.py
```

Rules and how each is coded: `backtest/config.py`. Latest results: `BACKTEST_RESULTS.md`.
Use your own 5m data (broker export) by saving `data/5m/<SYMBOL>.csv` with
`datetime,open,high,low,close,volume` (IST, bar start time).
