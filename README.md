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
python -m pytest                  # 30 tests
python scripts/calibrate.py 40    # measure the validator's own error rates
```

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
- Passing validation is evidence, not proof, and not a prediction of future profit.
