"""One-call strategy validation that combines every check, with an honest verdict."""
from __future__ import annotations

from functools import partial
from typing import Callable

import numpy as np
import pandas as pd

from .bootstrap import bootstrap_ci
from .hypothesis import mean_return_ttest
from .kelly import kelly_from_returns
from .metrics import alpha_beta, max_drawdown, sharpe_ratio, sortino_ratio
from .monte_carlo import monte_carlo_equity
from .multiple_testing import bonferroni, deflated_sharpe_ratio, effective_trials
from .walk_forward import all_param_returns, oos_from_returns, walk_forward_from_returns


def validate_strategy(prices, strategy: Callable, param_grid: dict, cost_bps: float = 2.0,
                      train: int = 750, test: int = 125, seed: int | None = 0,
                      trial_count: str = "raw", periods: int = 252) -> dict:
    """Search ``param_grid`` for a single-asset strategy, then try hard to disprove the best.

    ``strategy(prices, **params)`` returns positions (see ``backtest``). Everything
    else is handled by ``validate_returns``.
    """
    prices = pd.Series(prices, dtype=float)
    combos, rets = all_param_returns(prices, strategy, param_grid, cost_bps)
    return validate_returns(combos, rets, market_returns=prices.pct_change(), train=train, test=test,
                            seed=seed, trial_count=trial_count, periods=periods)


def validate_returns(combos: list[dict], rets: list[pd.Series], market_returns=None,
                     train: int = 750, test: int = 125, seed: int | None = 0,
                     trial_count: str = "raw", periods: int = 252, rf_annual: float = 0.0,
                     max_recommended_leverage: float = 1.0) -> dict:
    """Validate the best of many candidate strategies given each one's return series.

    The headline in-sample Sharpe is what a naive backtest would show. Every
    other number is a correction. The verdict passes only if the edge survives
    all of: multiple-testing deflation, bootstrap CI, out-of-sample hold-out,
    walk-forward and (if ``market_returns`` is given) a market-neutral alpha test.

    ``trial_count``: "raw" counts every config as an independent trial (strict;
    measured 2% false positives on pure noise, see scripts/calibrate.py).
    "effective" shrinks the count for correlated configs (more power, but ~8%
    false positives, above the nominal 5%).
    ``periods`` = bars per year, used ONLY to annualise Sharpe/Sortino
    (daily 252; 5-minute crypto 288*365 = 105120). Wrong value = wrong ratios.

    ``rf_annual``: the cash alternative. Every check is run on EXCESS returns (r - rf/periods), so
    a strategy that earns less than cash cannot pass. If your strategy sits in cash while flat,
    include that interest in the returns you pass in (flat periods then have zero excess).
    ``max_recommended_leverage`` caps the Kelly recommendation: Kelly ignores gap/liquidation risk.
    """
    if rf_annual:
        rets = [r - rf_annual / periods for r in rets]
    sharpe = partial(sharpe_ratio, periods=periods)
    if trial_count not in ("raw", "effective"):
        raise ValueError("trial_count must be 'raw' or 'effective'")
    sharpes = np.array([sharpe(r) for r in rets])
    best = int(np.argmax(sharpes))
    best_ret = rets[best]
    traded = best_ret[best_ret != 0]

    per_period = np.array([r.mean() / r.std(ddof=1) if r.std(ddof=1) > 0 else 0.0 for r in rets])
    live = np.array([r.std(ddof=1) > 0 for r in rets])  # drop always-flat configs
    n_eff = effective_trials(np.array([r.to_numpy() for r in rets])[live])
    n_for_dsr = int(live.sum()) if trial_count == "raw" else max(2, int(round(n_eff)))
    dsr = deflated_sharpe_ratio(best_ret, per_period[live], n_trials=n_for_dsr)

    pvals = np.array([mean_return_ttest(r)["p_value"] for r in rets])
    best_p = float(pvals[best])
    bonf_p = float(bonferroni(pvals[live])["adjusted"][np.flatnonzero(live).tolist().index(best)]) \
        if live[best] else 1.0

    ci = bootstrap_ci(best_ret, stat=sharpe, block_size=10, n_boot=1000, seed=seed)
    oos = oos_from_returns(combos, rets, metric=sharpe)
    wf = walk_forward_from_returns(combos, rets, train, test, metric=sharpe)
    mc = monte_carlo_equity(best_ret, mode="shuffle", seed=seed)
    kelly = kelly_from_returns(traded if len(traded) > 10 else best_ret, fraction=0.5)

    checks = {
        "deflated_sharpe_ratio > 0.95": dsr["significant_95"],
        "bootstrap 95% CI lower bound > 0": ci["low"] > 0,
        "out-of-sample Sharpe > 0": oos["out_of_sample"] > 0,
        "walk-forward Sharpe > 0": sharpe(wf.oos_returns) > 0,
    }
    exposure = None
    if market_returns is not None:
        ab = alpha_beta(best_ret, market_returns, periods=periods)
        alpha_p = mean_return_ttest(ab["alpha_returns"])["p_value"]
        exposure = {"beta": ab["beta"], "alpha_sharpe": ab["alpha_sharpe"], "alpha_p": alpha_p,
                    "r_squared": ab["r_squared"]}
        checks["market-neutral alpha t-test p < 0.05"] = alpha_p < 0.05
    verdict = "PASS" if all(checks.values()) else "FAIL"
    return {
        "best_params": combos[best],
        "n_configs_tried": len(combos),
        "naive_in_sample": {"sharpe": float(sharpes[best]), "sortino": sortino_ratio(best_ret, periods=periods),
                            "max_drawdown": max_drawdown(best_ret)},
        "t_test_p": best_p,
        "bonferroni_p": bonf_p,
        "deflated_sharpe": dsr,
        "bootstrap_sharpe_ci": ci,
        "out_of_sample": oos,
        "walk_forward": {"oos_sharpe": sharpe(wf.oos_returns), "mean_in_sample_sharpe": wf.mean_in_sample_sharpe,
                         "n_windows": len(wf.windows)},
        "monte_carlo": mc,
        "exposure": exposure,
        "n_effective_trials": n_eff,
        "half_kelly_in_sample": kelly["applied"],
        "checks": checks,
        "periods_per_year": periods,
        "verdict": verdict,
        # No validated edge -> no bet. Kelly on an in-sample winner is optimistic.
        "recommended_half_kelly": min(kelly["applied"], max_recommended_leverage) if verdict == "PASS" else 0.0,
        "rf_annual": rf_annual,
    }


def format_report(rep: dict) -> str:
    n = rep["naive_in_sample"]
    lines = [
        f"configs tried            : {rep['n_configs_tried']}" + (f"   (hurdle: cash {rep['rf_annual']:.1%}/yr)" if rep.get("rf_annual") else ""),
        f"best params              : {rep['best_params']}",
        f"naive in-sample Sharpe   : {n['sharpe']:.2f}   (Sortino {n['sortino']:.2f}, maxDD {n['max_drawdown']:.1%})",
        f"t-test p / Bonferroni p  : {rep['t_test_p']:.4f} / {rep['bonferroni_p']:.4f}",
        f"deflated Sharpe (DSR)    : {rep['deflated_sharpe']['dsr']:.3f}",
        f"bootstrap Sharpe 95% CI  : [{rep['bootstrap_sharpe_ci']['low']:.2f}, {rep['bootstrap_sharpe_ci']['high']:.2f}]",
        f"out-of-sample Sharpe     : {rep['out_of_sample']['out_of_sample']:.2f}  (in-sample {rep['out_of_sample']['in_sample']:.2f})",
        f"walk-forward Sharpe      : {rep['walk_forward']['oos_sharpe']:.2f}  over {rep['walk_forward']['n_windows']} windows",
        (f"market exposure (beta)  : {rep['exposure']['beta']:+.3f}   alpha Sharpe {rep['exposure']['alpha_sharpe']:.2f}, "
         f"alpha p {rep['exposure']['alpha_p']:.3f}") if rep.get("exposure") else "market exposure         : n/a",
        f"MC worst-5% drawdown     : {rep['monte_carlo']['max_drawdown']['p5_worst']:.1%}",
        f"effective trials         : {rep['n_effective_trials']:.1f} of {rep['n_configs_tried']} (correlated configs)",
        f"half-Kelly (in-sample)   : {rep['half_kelly_in_sample']:.2f}x -> recommended {rep['recommended_half_kelly']:.2f}x",
        "checks:",
    ]
    lines += [f"  [{'x' if ok else ' '}] {name}" for name, ok in rep["checks"].items()]
    lines.append(f"VERDICT: {rep['verdict']}")
    return "\n".join(lines)
