"""Run every quantlab tool on synthetic data. `python demo.py`"""
import numpy as np

from quantlab import (bootstrap_ci, detect_regimes, engle_granger, fit_garch11, format_report,
                      kelly_binary, monte_carlo_equity, pairs_backtest, sharpe_ratio, sma_crossover,
                      validate_strategy, volatility_clustering_test)
from quantlab.data import cointegrated_pair, garch_returns, random_walk_prices, trending_prices

GRID = {"fast": [5, 10, 20, 30, 40], "slow": [50, 80, 120, 160, 200]}


def section(t):
    print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


section("A. Pure noise (no edge exists). Best of 25 SMA configs, naive vs validated")
print(format_report(validate_strategy(random_walk_prices(2500, seed=3), sma_crossover, GRID)))

section("B. Series with real, slow-switching trends")
print(format_report(validate_strategy(trending_prices(2500, seed=3), sma_crossover, GRID)))

section("C. Volatility clustering + GARCH on a clustered series")
r = garch_returns(4000, seed=1)
t = volatility_clustering_test(r)
print(f"Ljung-Box p (returns)  : {t['returns']['p_value']:.3f}")
print(f"Ljung-Box p (returns^2): {t['squared_returns']['p_value']:.2e}  -> clustering={t['clustering_detected']}")
g = fit_garch11(r)
print(f"GARCH(1,1): alpha={g['alpha']:.3f} beta={g['beta']:.3f} persistence={g['persistence']:.3f} "
      f"next-day vol={g['next_period_vol']:.2%}")

section("D. Market regime detection")
out = detect_regimes(r, k=2)
print(out["summary"].round(5).to_string())

section("E. Statistical arbitrage on a cointegrated pair")
y, x = cointegrated_pair(2000, seed=4)
eg = engle_granger(np.log(y), np.log(x))
print(f"hedge ratio={eg['beta']:.3f} ADF={eg['adf_stat']:.2f} (5% crit {eg['critical']['5%']}) "
      f"cointegrated={eg['cointegrated_5pct']} half-life={eg['half_life']:.1f} bars")
for bps in (0, 5, 20):
    pr = pairs_backtest(y, x, cost_bps=bps)
    print(f"  cost {bps:>2} bps/leg -> Sharpe {sharpe_ratio(pr):5.2f}")

section("F. Kelly, Monte Carlo and bootstrap on the pairs strategy")
pr = pairs_backtest(y, x, cost_bps=5)
print("Kelly for 55% win, 1:1 payoff:", round(kelly_binary(0.55, 1.0), 3))
ci = bootstrap_ci(pr, block_size=10, seed=0)
print(f"Sharpe {ci['point']:.2f}, 95% CI [{ci['low']:.2f}, {ci['high']:.2f}]")
mc = monte_carlo_equity(pr[pr != 0], mode="bootstrap", seed=0)
print("MC drawdown p5/median:", f"{mc['max_drawdown']['p5_worst']:.1%} / {mc['max_drawdown']['median']:.1%}",
      "| P(loss):", f"{mc['prob_loss']:.1%}")
