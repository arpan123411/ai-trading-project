# Backtest results: 23 Sep – 21 Dec 2026 (5m, Yahoo Finance)

212 F&O stocks, Nifty 50 for market tone. 55 tradeable sessions (the first 5 were used to build the RVOL baseline).
₹1,00,000 capital, ₹1,000 risk per trade, 5× max total exposure, 1 trade per stock per day. Costs include 0.02% slippage per side on stop fills plus discount-broker MIS charges.

| Metric | Value |
|---|---|
| Trades | 310 (5.6/day) |
| Win rate | 43.6% |
| Avg R, gross / net | +0.07R / −0.06R |
| Profit factor | 0.88 |
| Gross P&L / charges / **net** | +₹20,714 / −₹40,880 / **−₹20,166 (−20.2%)** |
| Max drawdown | −₹27,323 (−26.8%) |
| Worst day / best day | −₹8,506 / +₹5,906 |

**Key findings**
- Before costs the edge is thin (+0.07R; SE of mean ≈ 0.066R, so it is not statistically different from zero). Charges average ₹132 per trade, about 0.13R, which turns it negative.
- Buys were roughly breakeven (+0.01R, 174 trades). Sells lost (−0.15R, 136 trades).
- Tight stops are the worst: trades with 0.30–0.45% risk netted −0.23R (gross −0.07R plus 0.16R of costs). Trades with 0.45–0.60% risk netted +0.07R.
- 10:00–11:00 entries lost (−0.24R on 99 trades); 11:00–12:00 entries made money (+0.27R).

**Rule variants (net ₹)**

| Variant | Trades | Net |
|---|---|---|
| As written | 310 | −20,166 |
| All out at T1 (1.5R) | 333 | −30,223 |
| All out at T2 (2R) | 301 | +4,388 |
| Split, no move to BE | 301 | −15,500 |
| T1 2R / T2 3R | 261 | +612 |
| RVOL ≥ 2.0 | 265 | +9,041 |
| RVOL ≥ 1.2 | 330 | −45,120 |
| No sector filter | 340 | −34,819 |
| No Nifty filter | 364 | −4,791 |
| Cutoff 13:30 | 274 | −17,041 |
| Longs only | 180 | −3,148 |
| Shorts only | 144 | −25,648 |

Caveat: these are 3 months of data in one market regime. Differences between variants are mostly within noise, so treat them as hypotheses to test on longer data, not as settings to adopt.
