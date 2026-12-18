# ai-trading-project: `quantlab`

A toolkit for answering one question about a trading strategy: **is the edge real, or did I get lucky?**
Pure `numpy` + `pandas`, no other dependencies. Most of it is *validation*; only stat-arb is an actual strategy.

| # | Wishlist item | Where | What it does |
|---|---|---|---|
| 1 | Monte Carlo simulation | `monte_carlo.py` | GBM price paths; shuffle/bootstrap a strategy's returns to get the range of drawdowns and outcomes |
| 2 | Walk-forward optimisation | `walk_forward.py` | Tune on a train window, trade the next unseen window, roll forward |
| 3 | Sharpe & Sortino | `metrics.py` | Annualised ratios, max drawdown |
| 4 | Kelly criterion | `kelly.py` | Binary formula + exact log-growth optimiser; fractional Kelly |
| 5 | Bootstrapping | `bootstrap.py` | Circular block bootstrap CIs for any statistic |
| 6 | Market regime detection | `regimes.py` | Gaussian HMM (analysis) and a causal vol-regime flag (tradable) |
| 7 | Statistical arbitrage | `stat_arb.py` | Engle-Granger cointegration, half-life, rolling-hedge pairs backtest |
| 8 | Hypothesis testing | `hypothesis.py` | One-sided t-test; circular-shift permutation test of the signal |
| 9 | Out-of-sample validation | `walk_forward.py` | Pick params on first 70%, score once on the rest |
| 10 | Volatility clustering | `volatility.py` | Ljung-Box on r and r², EWMA, GARCH(1,1) |
| 11 | Multiple-testing bias | `multiple_testing.py` | Bonferroni / Holm / BH-FDR, Deflated Sharpe Ratio, effective trial count |

`validate.py` combines everything: `validate_strategy(prices, strategy, param_grid)` returns a PASS/FAIL verdict.

```bash
python demo.py                    # every tool on synthetic data
python -m pytest                  # tests
python scripts/calibrate.py 40    # measure the validator's own error rates
```

## Results on real data (BTC_USDT 5-minute, Crypto.com, 2026-06-21 to 2026-12-18, 180 days)

`python scripts/run_btc.py` and `python scripts/run_regime.py` (costs assumed 10 bps per unit turnover).

- BTC fell 30% over the window. A constant short had Sharpe +1.2; a constant long, -1.2. Any trend strategy must beat that.
- **SMA trend-following** (long-only and long/short): fails every check. Gains in the 60-day sample came from short exposure, not skill.
- **Volatility-regime gate on trend** (always / high-vol only / low-vol only; 24 configs): **0 of 24 configs positive after costs**;
  deflated Sharpe 0.000, market-neutral alpha p = 0.74. Verdict FAIL. Low-vol-only is worst (-7.3 mean Sharpe).
- **BTC/ETH pairs trading** (`python scripts/run_pairs.py`, 18 configs): **FAIL, and not because of costs.** The pair is not
  cointegrated over the 180 days (Engle-Granger ADF -1.24 vs -3.34 needed) and the hedge ratio drifts between 0.63 and 1.96
  month to month. Gross Sharpe at 0 bps is already -1.84. Correlated returns (0.87) are not the same as cointegrated prices.
- **Volatility targeting** (`python scripts/run_voltarget.py`; BTC daily 2020-09 to 2026-12, 6.2 years, 10 bps costs): it works as
  **risk control, not as an edge**. Primary variant (30-day half-life, no leverage) cut volatility 57% -> 47% and max drawdown
  -77% -> -68%, but Sharpe was 0.51 vs 0.54 for buy-and-hold. Paired Sharpe difference -0.03, 95% CI [-0.19, +0.13]: not
  distinguishable from zero for any of 4 variants, on daily or 5-minute data. Leverage (cap 2) made it worse.
- **Cross-sectional momentum** (`python scripts/run_xsmom.py`; 102 Crypto.com USDT spot coins, daily, 2020-12 to 2026-12,
  point-in-time top-30 liquidity universe, weekly rebalance, 8 pre-committed variants, 10 bps): **FAIL.** The pre-committed
  primary (28-day lookback, long/short) had Sharpe -0.16. Long/short Sharpe falls monotonically with lookback
  (0.22, 0.01, -0.16, -0.37), i.e. no momentum premium. Long-only variants are just the crypto market (beta 0.99, alpha p = 0.30)
  and none beats the equal-weight universe (paired differences all inside their CIs). Best variant: first-half Sharpe 0.84,
  second-half -0.06. Results are upper bounds: delisted coins are missing (survivorship) and short-leg funding is not modelled.
- **Funding-rate carry** (`python scripts/run_carry.py`; long spot + short perp, BTC/ETH/SOL, 2021-08 to 2026-12, 6 variants):
  the only idea so far with a **statistically real** edge, but **not worth trading**. BTC always-on earns +19.6% cumulative
  from funding (price/basis -0.3%), i.e. **2.7%/yr on capital** (3x-margined perp leg), concentrated in 2024 (+10.5%) and fading
  (2025 +3.4%, 2026 +1.9%); 2021-23 were slightly negative. Against a 4% cash alternative every variant has *negative* excess return.
  The verdict is PASS only if cash yields ~0%; at 2% or 4% it FAILS. Funding is read as a per-hour rate (an upper bound).
  Hidden risks Sharpe does not show: worst 1-day rally BTC +21%, ETH +23%, SOL +49% (a 3x short liquidates near +30%),
  plus exchange/counterparty risk.
- **Risk 1% per trade for a 1.5R target** (`python scripts/run_rr.py`; BTC, SMA-crossover and Donchian entries, stops 1x/2x ATR, 10 bps/side):
  break-even needs a win rate above 1/(1+1.5) = 40% *before* costs; costs in R are `2*cost / stop%`, so tight stops are fatal.
  **5-minute: unviable.** Stops are 0.14-0.38% of price, so costs eat 0.6-2.0R per trade; net E[R] -0.65 to -2.06, account -94% in the
  sample. **Daily: inconclusive.** Costs are only 0.03-0.06R; best variant (SMA 2xATR) E[R] +0.155 net on 44 trades,
  t = 0.9, p = 0.18, Bonferroni p = 0.72 (4 trials). Both halves positive and it beat 99% of random-entry runs, but 44 trades is too few to tell.
- Volatility *clustering* is real and very strong (Ljung-Box on r^2, p ~ 0) but it predicts risk, not direction, so it does not
  by itself create a directional edge. It is better suited to position sizing (volatility targeting) than to gating signals.

## Honest limitations

- **Tested on synthetic data only.** Nothing here has seen a real market. Load yours with `quantlab.data.load_prices_csv`.
- **Calibration (40 seeds, 10 years of daily bars, 25 SMA configs):** the deflated-Sharpe check passes noise 2% of the
  time (good) but detects a genuine trend edge only 55% of the time. It is conservative: real edges get rejected too.
  `trial_count="effective"` raises power to 75% but false positives to 8%, above the nominal 5%, so it is opt-in.
- A single noise series can pass 3 of 4 checks by luck (see demo A). Do not trust any one check, only the combination.
- `detect_regimes` fits on the whole sample (look-ahead). Use `causal_vol_regime` for trading.
- The permutation test is slightly anti-conservative when positions are very persistent.
- Stat-arb: Engle-Granger critical values assume one pre-chosen pair. Scanning many pairs is multiple testing:
  correct for it. Edge is also fragile to costs (demo E: Sharpe 1.0 at 0 bps, 0.5 at 20 bps).
- Kelly on in-sample returns is optimistic; the validator recommends 0x unless the strategy passes.
- Set `rf_annual` in `validate_returns` when judging low-volatility strategies: against a zero hurdle a strategy earning less than cash can still show a high Sharpe.
- Passing validation is evidence, not proof, and not a prediction of future profit.
