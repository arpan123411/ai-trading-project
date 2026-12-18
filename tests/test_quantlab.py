import numpy as np
import pandas as pd
import pytest

from quantlab import (backtest, benjamini_hochberg, bonferroni, bootstrap_ci, deflated_sharpe_ratio,
                      detect_regimes, engle_granger, ewma_volatility, expected_max_sharpe,
                      fit_garch11, holm, kelly_binary, kelly_from_returns, max_drawdown,
                      mean_return_ttest, monte_carlo_equity, out_of_sample_validation,
                      pairs_backtest, position_permutation_test, sharpe_ratio, simulate_gbm,
                      sma_crossover, sortino_ratio, validate_strategy, volatility_clustering_test,
                      walk_forward_optimize)
from quantlab.data import cointegrated_pair, garch_returns, random_walk_prices, trending_prices
from quantlab.multiple_testing import effective_trials
from quantlab.regimes import causal_vol_regime
from quantlab.walk_forward import walk_forward_splits

GRID = {"fast": [5, 10, 20], "slow": [50, 100]}


# --- metrics -----------------------------------------------------------------
def test_sharpe_known_value():
    r = np.array([0.01, -0.01, 0.01, -0.01, 0.02])
    expected = r.mean() / r.std(ddof=1) * np.sqrt(252)
    assert sharpe_ratio(r) == pytest.approx(expected)


def test_sortino_ignores_upside():
    base = np.array([0.01, -0.02, 0.01, -0.01])
    bigger_upside = np.array([0.05, -0.02, 0.05, -0.01])
    assert sortino_ratio(bigger_upside) > sortino_ratio(base)


def test_max_drawdown():
    assert max_drawdown([0.1, -0.5, 0.2]) == pytest.approx(-0.5)
    assert max_drawdown([0.01, 0.02]) == 0.0


# --- backtest has no look-ahead -----------------------------------------------
def test_backtest_lags_positions():
    prices = pd.Series([100.0, 110.0, 99.0])
    pos = pd.Series([1.0, 1.0, 1.0])
    r = backtest(prices, pos)
    assert r.iloc[0] == 0.0                 # nothing held before the first signal
    assert r.iloc[1] == pytest.approx(0.1)  # bar-0 position earns bar-1 return (not bar 0's)
    assert r.iloc[2] == pytest.approx(99 / 110 - 1)


def test_sma_is_causal():
    p = random_walk_prices(600, seed=1)
    full = sma_crossover(p, 10, 50)
    trunc = sma_crossover(p.iloc[:400], 10, 50)
    pd.testing.assert_series_equal(full.iloc[:400], trunc)


# --- kelly ---------------------------------------------------------------------
def test_kelly_binary():
    assert kelly_binary(0.6, 1.0) == pytest.approx(0.2)
    assert kelly_binary(0.4, 1.0) < 0


def test_kelly_from_returns_matches_coin_flip():
    r = np.array([1.0, -1.0] * 600 + [1.0] * 120 * 2)[:1200]  # placeholder, replaced below
    r = np.array([0.1] * 60 + [-0.1] * 40)
    k = kelly_from_returns(r, max_leverage=20)
    assert k["full_kelly"] == pytest.approx(kelly_binary(0.6, 1.0) / 0.1, rel=0.02)


def test_kelly_zero_when_no_edge():
    assert kelly_from_returns(np.array([0.1, -0.1] * 50))["full_kelly"] == 0.0


# --- monte carlo / bootstrap -----------------------------------------------------
def test_gbm_shape_and_start():
    p = simulate_gbm(100, n_steps=50, n_paths=20, seed=0)
    assert p.shape == (20, 51) and np.all(p[:, 0] == 100) and np.all(p > 0)


def test_mc_shuffle_keeps_final_return():
    r = np.random.default_rng(0).normal(0.001, 0.01, 300)
    out = monte_carlo_equity(r, mode="shuffle", n_sims=300, seed=1)
    assert out["final_return"]["p5"] == pytest.approx(out["final_return"]["p95"])
    assert out["max_drawdown"]["p5_worst"] <= out["max_drawdown"]["median"]


def test_bootstrap_ci_contains_point_and_is_ordered():
    r = np.random.default_rng(2).normal(0.0008, 0.01, 1000)
    ci = bootstrap_ci(r, n_boot=500, block_size=5, seed=3)
    assert ci["low"] < ci["point"] < ci["high"]


# --- hypothesis ------------------------------------------------------------------
def test_ttest_detects_edge_and_not_noise():
    rng = np.random.default_rng(4)
    assert mean_return_ttest(rng.normal(0.003, 0.01, 1000))["p_value"] < 0.01
    assert mean_return_ttest(rng.normal(0.0, 0.01, 1000))["p_value"] > 0.01


def test_permutation_test_separates_trend_from_noise():
    def med_p(make):
        ps = []
        for seed in range(1, 7):
            p = make(seed)
            pos = sma_crossover(p, 10, 50)
            ps.append(position_permutation_test(p.pct_change().fillna(0), pos, n_perm=300, seed=0)["p_value"])
        return float(np.median(ps))
    assert med_p(lambda s: trending_prices(2500, persistence=0.995, seed=s)) < 0.05
    assert med_p(lambda s: random_walk_prices(2500, seed=s)) > 0.15


# --- walk-forward / OOS ------------------------------------------------------------
def test_walk_forward_splits_do_not_overlap_test():
    splits = list(walk_forward_splits(1000, 400, 100))
    assert len(splits) == 6
    for (tr, te), (_, te2) in zip(splits, splits[1:]):
        assert tr.stop == te.start and te.stop == te2.start


def test_walk_forward_runs():
    p = trending_prices(1500, seed=6)
    res = walk_forward_optimize(p, sma_crossover, GRID, train=500, test=100)
    assert len(res.windows) == 10 and len(res.oos_returns) == 1000


def test_oos_validation_structure():
    p = trending_prices(1500, seed=6)
    out = out_of_sample_validation(p, sma_crossover, GRID)
    assert set(out) >= {"params", "in_sample", "out_of_sample", "degradation"}


# --- regimes / volatility ----------------------------------------------------------
def test_detect_regimes_separates_vol():
    rng = np.random.default_rng(7)
    r = np.concatenate([rng.normal(0, 0.005, 800), rng.normal(0, 0.03, 200)])
    out = detect_regimes(r, k=2)
    s = out["summary"]
    assert s.loc[1, "vol"] > 3 * s.loc[0, "vol"]
    assert out["labels"].iloc[:800].mean() < 0.2 and out["labels"].iloc[800:].mean() > 0.8


def test_hmm_beats_mixture_on_persistent_regimes():
    rng = np.random.default_rng(7)
    r = np.concatenate([rng.normal(0, 0.005, 800), rng.normal(0, 0.03, 200)])
    truth = np.r_[np.zeros(800), np.ones(200)]
    acc = lambda m: np.mean(detect_regimes(r, 2, method=m)["labels"].to_numpy() == truth)  # noqa: E731
    assert acc("hmm") > 0.95
    assert acc("hmm") > acc("mixture")
    out = detect_regimes(r, 2)
    assert out["expected_duration_bars"][1] > 20


def test_causal_regime_has_no_lookahead():
    r = pd.Series(garch_returns(800, seed=8))
    full = causal_vol_regime(r)
    trunc = causal_vol_regime(r.iloc[:500])
    pd.testing.assert_series_equal(full.iloc[:500], trunc)


def test_clustering_test_on_garch_vs_iid():
    g = garch_returns(3000, alpha=0.12, beta=0.85, seed=9)
    iid = np.random.default_rng(9).normal(0, 0.01, 3000)
    assert volatility_clustering_test(g)["clustering_detected"]
    assert not volatility_clustering_test(iid)["clustering_detected"]


def test_garch_recovers_parameters():
    r = garch_returns(6000, alpha=0.08, beta=0.90, seed=10)
    fit = fit_garch11(r)
    assert fit["converged"]
    assert fit["alpha"] == pytest.approx(0.08, abs=0.04)
    assert fit["persistence"] == pytest.approx(0.98, abs=0.03)


def test_ewma_vol_length():
    assert len(ewma_volatility(garch_returns(500, seed=1))) == 500


# --- stat arb --------------------------------------------------------------------
def test_engle_granger_accepts_pair_and_rejects_random_walks():
    y, x = cointegrated_pair(1500, seed=11)
    ok = engle_granger(np.log(y), np.log(x))
    assert ok["cointegrated_5pct"] and ok["beta"] == pytest.approx(1.2, abs=0.1)
    rng = np.random.default_rng(12)
    a, b = np.cumsum(rng.normal(size=1500)), np.cumsum(rng.normal(size=1500))
    assert not engle_granger(a, b)["cointegrated_5pct"]


def test_pairs_backtest_profits_on_cointegrated_pair():
    y, x = cointegrated_pair(2000, seed=13)
    r = pairs_backtest(y, x, cost_bps=0)
    assert sharpe_ratio(r) > 0.5


# --- multiple testing ---------------------------------------------------------------
def test_corrections_ordering():
    p = np.array([0.001, 0.01, 0.03, 0.04, 0.5])
    b, h, bh = bonferroni(p), holm(p), benjamini_hochberg(p)
    assert np.all(b["adjusted"] >= h["adjusted"] - 1e-12)
    assert np.all(h["adjusted"] >= bh["adjusted"] - 1e-12)
    assert b["adjusted"][0] == pytest.approx(0.005)


def test_expected_max_sharpe_grows_with_trials():
    assert expected_max_sharpe(1000, 0.0004) > expected_max_sharpe(10, 0.0004) > 0


def test_best_of_many_random_strategies_is_not_significant():
    """The core multiple-testing demo: pick the best of 200 coin-flip strategies."""
    rng = np.random.default_rng(14)
    rets = rng.normal(0, 0.01, (200, 750))
    sr = rets.mean(1) / rets.std(1, ddof=1)
    best = int(np.argmax(sr))
    naive_p = mean_return_ttest(rets[best])["p_value"]
    assert naive_p < 0.05                                     # looks 'significant' naively
    assert not deflated_sharpe_ratio(rets[best], sr)["significant_95"]   # deflation exposes it
    assert not bonferroni(np.array([mean_return_ttest(r)["p_value"] for r in rets]))["reject"].any()


def test_effective_trials_bounds():
    rng = np.random.default_rng(20)
    base = rng.normal(size=500)
    same = np.array([base * (1 + 0.001 * i) for i in range(10)])
    indep = rng.normal(size=(10, 500))
    assert effective_trials(same) == pytest.approx(1.0, abs=0.05)
    assert 7 < effective_trials(indep) <= 10


def test_stats_helpers_match_known_values():
    from quantlab._stats import chi2_sf, norm_ppf, t_sf
    assert chi2_sf(18.307, 10) == pytest.approx(0.05, abs=1e-4)
    assert t_sf(2.228, 10) == pytest.approx(0.025, abs=1e-4)
    assert t_sf(-2.228, 10) == pytest.approx(0.975, abs=1e-4)
    assert norm_ppf(0.975) == pytest.approx(1.95996, abs=1e-4)


def test_alpha_beta_separates_exposure_from_skill():
    from quantlab.metrics import alpha_beta
    rng = np.random.default_rng(30)
    asset = rng.normal(0, 0.01, 5000)
    pure_short = -asset                                  # no skill, just short
    ab = alpha_beta(pure_short, asset)
    assert ab["beta"] == pytest.approx(-1.0, abs=1e-6) and abs(ab["alpha_sharpe"]) < 1e-6
    skilled = 0.5 * asset + rng.normal(0.0008, 0.002, 5000)
    ab2 = alpha_beta(skilled, asset)
    assert ab2["beta"] == pytest.approx(0.5, abs=0.05) and ab2["alpha_sharpe"] > 3


def test_regime_filtered_trend_is_causal_and_gates():
    from quantlab.strategies import regime_filtered_trend
    p = random_walk_prices(1500, seed=31)
    full = regime_filtered_trend(p, 10, 50, gate=1, window=20)
    trunc = regime_filtered_trend(p.iloc[:900], 10, 50, gate=1, window=20)
    pd.testing.assert_series_equal(full.iloc[:900], trunc)
    hi = regime_filtered_trend(p, 10, 50, gate=1, window=20)
    lo = regime_filtered_trend(p, 10, 50, gate=2, window=20)
    assert ((hi != 0) & (lo != 0)).sum() == 0            # regimes are mutually exclusive
    base = regime_filtered_trend(p, 10, 50, gate=0)
    assert (hi != 0).sum() < (base != 0).sum()


def test_vol_target_weights_scale_inversely_with_vol_and_respect_cap():
    from quantlab.strategies import vol_target_positions
    rng = np.random.default_rng(40)
    calm = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.005, 800)))
    wild = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.03, 800)))
    wc = vol_target_positions(calm, target_vol=0.5, halflife=30, cap=3.0).iloc[-1]
    ww = vol_target_positions(wild, target_vol=0.5, halflife=30, cap=3.0).iloc[-1]
    assert wc > ww > 0
    assert vol_target_positions(calm, 0.5, 30, cap=1.0).max() <= 1.0
    # realised vol of the targeted return stream is closer to target than the raw asset
    tgt = backtest(wild, vol_target_positions(wild, 0.5, 30, cap=1.0))
    assert tgt.iloc[100:].std() * np.sqrt(365) < wild.pct_change().iloc[100:].std() * np.sqrt(365)


def test_vol_target_is_causal_and_rebalances():
    from quantlab.strategies import vol_target_positions
    p = random_walk_prices(900, seed=41)
    full = vol_target_positions(p, 0.5, 20, 1.0, periods=252)
    trunc = vol_target_positions(p.iloc[:600], 0.5, 20, 1.0, periods=252)
    pd.testing.assert_series_equal(full.iloc[:600], trunc)
    # target low enough that the cap never binds, so weights genuinely move every bar
    daily = vol_target_positions(p, 0.05, 20, 1.0, periods=252)
    weekly = vol_target_positions(p, 0.05, 20, 1.0, periods=252, rebalance_every=5)
    assert weekly.diff().ne(0).sum() < daily.diff().ne(0).sum() / 3


def test_paired_sharpe_difference():
    from quantlab.bootstrap import paired_sharpe_difference
    rng = np.random.default_rng(42)
    m = rng.normal(0.0002, 0.01, 3000)
    same = paired_sharpe_difference(m, m, n_boot=300, seed=0)
    assert same["difference"] == 0 and not same["significant"]
    better = m + 0.0015                                   # strictly better, same noise
    assert paired_sharpe_difference(better, m, n_boot=300, seed=0)["significant"]


# --- end to end --------------------------------------------------------------------------
def test_validator_fails_noise():
    rep = validate_strategy(random_walk_prices(2500, seed=15), sma_crossover,
                            {"fast": [5, 10, 20, 30], "slow": [50, 100, 150, 200]})
    assert rep["verdict"] == "FAIL"
    assert rep["recommended_half_kelly"] == 0.0   # no validated edge -> no bet


# --- cross-sectional momentum -------------------------------------------------------
def _panel(n_days=700, n_coins=30, drift_sd=0.0, seed=50):
    """Coins with persistent individual drifts (momentum exists iff drift_sd > 0)."""
    rng = np.random.default_rng(seed)
    drifts = rng.normal(0, drift_sd, n_coins)
    r = drifts + rng.normal(0, 0.03, (n_days, n_coins))
    idx = pd.date_range("2021-01-01", periods=n_days, freq="D")
    close = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=[f"C{i}" for i in range(n_coins)])
    return close


def test_momentum_weights_structure_and_neutrality():
    from quantlab.crosssection import momentum_weights
    close = _panel()
    w = momentum_weights(close, lookback=28, quantile=0.2, long_short=True, rebalance_every=7)
    live = w.iloc[60:]
    assert np.allclose(live.sum(axis=1), 0.0, atol=1e-12)            # dollar neutral
    assert np.allclose(live.abs().sum(axis=1), 1.0, atol=1e-12)      # gross 1
    lo = momentum_weights(close, 28, 0.2, long_short=False)
    assert np.allclose(lo.iloc[60:].sum(axis=1), 1.0) and (lo >= 0).all().all()
    assert (w.iloc[:25] == 0).all().all()                            # no signal before the lookback exists
    # weights only change on rebalance bars
    changes = w.diff().abs().sum(axis=1).to_numpy()
    assert (changes[np.arange(len(w)) % 7 != 0] == 0).all()


def test_momentum_is_causal():
    from quantlab.crosssection import backtest_weights, momentum_weights
    close = _panel(500)
    full = momentum_weights(close, 28, 0.2)
    trunc = momentum_weights(close.iloc[:300], 28, 0.2)
    pd.testing.assert_frame_equal(full.iloc[:300], trunc)
    # P&L through bar 299 must be identical whether or not later data exists
    pd.testing.assert_series_equal(backtest_weights(close, full).iloc[:300],
                                   backtest_weights(close.iloc[:300], trunc), check_exact=False)


def test_momentum_earns_when_planted_and_not_when_absent():
    from quantlab.crosssection import backtest_weights, momentum_weights
    planted = _panel(drift_sd=0.004)                                  # persistent winners/losers
    none = _panel(drift_sd=0.0, seed=51)
    s_plant = sharpe_ratio(backtest_weights(planted, momentum_weights(planted, 28), 0), periods=365)
    s_none = sharpe_ratio(backtest_weights(none, momentum_weights(none, 28), 0), periods=365)
    assert s_plant > 1.5 and abs(s_none) < 1.5


def test_point_in_time_universe_ranks_by_liquidity_and_needs_history():
    from quantlab.crosssection import point_in_time_universe
    idx = pd.date_range("2022-01-01", periods=200, freq="D")
    close = pd.DataFrame(100.0, index=idx, columns=list("ABCD"))
    close.loc[idx[:120], "D"] = np.nan                                # D lists on day 120
    dv = pd.DataFrame({"A": 4.0, "B": 3.0, "C": 2.0, "D": 9.0}, index=idx)  # D is most liquid but new
    u = point_in_time_universe(close, dv, top_n=2, window=10, min_history=30)
    assert u.iloc[100].tolist() == [True, True, False, False]         # D absent: no data yet
    assert not u.loc[idx[125], "D"]                                   # D still lacks min_history
    assert u.loc[idx[199], "D"] and u.loc[idx[199], "A"] and not u.loc[idx[199], "B"]


# --- funding carry ------------------------------------------------------------------
def _carry_inputs(n=120, hourly_rate=1e-5, seed=60):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2022-01-01", periods=n, freq="D", tz="UTC")
    px = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.03, n)), index=idx)
    hours = pd.date_range(idx[0], periods=n * 24, freq="h")
    rate = pd.Series(hourly_rate, index=hours)
    return px, rate


def test_daily_funding_sums_24_hours_and_ffills_gaps():
    from quantlab.carry import daily_funding
    px, rate = _carry_inputs(10, 1e-5)
    d = daily_funding(rate)
    assert np.allclose(d.iloc[:9], 24e-5)
    gappy = rate.drop(rate.index[30:34])                        # 4 missing hours on day 2
    assert np.allclose(daily_funding(gappy).iloc[:9], 24e-5)    # forward-filled, no loss


def test_perfect_hedge_earns_funding_only_and_negative_funding_costs():
    from quantlab.carry import carry_returns, daily_funding
    px, rate = _carry_inputs(120, 1e-5)
    r = carry_returns(px, px, daily_funding(rate), cost_bps=0)  # perp == spot: price legs cancel
    assert r.iloc[0] == 0.0                                    # lagged: flat on day 0
    assert np.allclose(r.iloc[1:], 24e-5) and r.iloc[1:].std() < 1e-12
    neg = carry_returns(px, px, daily_funding(-rate), cost_bps=0)
    assert (neg.iloc[1:] < 0).all()                             # shorts pay when funding < 0


def test_carry_costs_only_on_switches_and_signal_is_causal():
    from quantlab.carry import carry_returns, daily_funding, funding_signal
    px, rate = _carry_inputs(200, 1e-5)
    f = daily_funding(rate)
    always = carry_returns(px, px, f, cost_bps=10)
    total_cost = (carry_returns(px, px, f, cost_bps=0) - always).sum()
    assert total_cost == pytest.approx(2 * 10 / 1e4)            # one entry only, never exited
    sig_full = funding_signal(f, 7, 0.05)
    sig_trunc = funding_signal(f.iloc[:100], 7, 0.05)
    pd.testing.assert_series_equal(sig_full.iloc[:100], sig_trunc)


def test_funding_signal_switches_with_regime_and_filter_avoids_negative_funding():
    from quantlab.carry import carry_returns, daily_funding, funding_signal
    px, _ = _carry_inputs(240, 1e-5)
    hours = pd.date_range(px.index[0], periods=240 * 24, freq="h")
    rate = pd.Series(np.where(np.arange(len(hours)) < 120 * 24, 2e-5, -2e-5), index=hours)  # +, then -
    f = daily_funding(rate)
    sig = funding_signal(f, 7, 0.0)
    assert sig.iloc[50] == 1.0 and sig.iloc[200] == 0.0
    always = carry_returns(px, px, f, cost_bps=0).sum()
    filt = carry_returns(px, px, f, signal=sig, cost_bps=0).sum()
    assert filt > always                                        # skipping the negative regime helps


def test_validator_rf_hurdle_blocks_strategies_that_lose_to_cash():
    rng = np.random.default_rng(70)
    idx = pd.date_range("2021-01-01", periods=1500, freq="D")
    steady = pd.Series(0.00012 + rng.normal(0, 0.0003, 1500), index=idx)   # ~4.5%/yr, tiny vol
    junk = pd.Series(rng.normal(0, 0.0003, 1500), index=idx)
    combos = [{"k": 0}, {"k": 1}]
    kw = dict(train=365, test=90, periods=365)
    assert validate_returns_(combos, [steady, junk], rf_annual=0.0, **kw)["verdict"] == "PASS"
    out = validate_returns_(combos, [steady, junk], rf_annual=0.08, **kw)   # cash pays more than steady earns
    assert out["verdict"] == "FAIL" and out["recommended_half_kelly"] == 0.0


def validate_returns_(*a, **k):
    from quantlab.validate import validate_returns
    return validate_returns(*a, **k)


def test_carry_flat_periods_earn_cash():
    from quantlab.carry import carry_returns, daily_funding
    px, rate = _carry_inputs(60, 1e-5)
    sig = pd.Series(0.0, index=px.index)
    r = carry_returns(px, px, daily_funding(rate), sig, cost_bps=10, cash_yield=0.0365)
    assert np.allclose(r.iloc[1:], 0.0365 / 365)           # never held: earns only cash, pays no cost


# --- risk/reward brackets -------------------------------------------------------------
def _bars(rows):
    idx = pd.date_range("2024-01-01", periods=len(rows), freq="D")
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


def test_breakeven_win_rate_and_sizing():
    from quantlab.rr import breakeven_win_rate, position_size
    assert breakeven_win_rate(1.5) == pytest.approx(0.4)
    assert breakeven_win_rate(2.0) == pytest.approx(1 / 3)
    assert breakeven_win_rate(1.5, cost_r=0.25) == pytest.approx(0.5)
    s = position_size(equity=10_000, entry=100, stop=98, risk_frac=0.01)
    assert s["units"] == pytest.approx(50) and s["risk_at_stop"] == pytest.approx(0.01)
    assert s["leverage"] == pytest.approx(0.5)
    capped = position_size(10_000, 100, 99.9, 0.01, max_leverage=2)       # 0.1 stop would need 10x
    assert capped["leverage"] == pytest.approx(2) and capped["risk_at_stop"] < 0.01


def test_bracket_outcomes_target_stop_same_bar_time_and_fill_timing():
    from quantlab.rr import simulate_brackets
    sig = lambda n, i, d: pd.Series([d if k == i else 0 for k in range(n)],
                                    index=pd.date_range("2024-01-01", periods=n, freq="D"))
    dist = lambda n: pd.Series(2.0, index=pd.date_range("2024-01-01", periods=n, freq="D"))
    # long, entry 100 (next open), stop 98, target 103 (1.5 x 2)
    up = _bars([(99, 99, 99, 99), (100, 101, 99.5, 100.5), (100.5, 103.5, 100, 103), (103, 104, 102, 103)])
    t = simulate_brackets(up, sig(4, 0, 1), dist(4), rr=1.5, cost_bps=0)
    assert len(t) == 1 and t.iloc[0]["reason"] == "target" and t.iloc[0]["R"] == pytest.approx(1.5)
    assert t.iloc[0]["entry"] == 100                                      # filled at the NEXT bar's open
    down = _bars([(99, 99, 99, 99), (100, 100.5, 97.5, 98), (98, 99, 97, 98)])
    t = simulate_brackets(down, sig(3, 0, 1), dist(3), rr=1.5, cost_bps=0)
    assert t.iloc[0]["reason"] == "stop" and t.iloc[0]["R"] == pytest.approx(-1.0)
    both = _bars([(99, 99, 99, 99), (100, 104, 97, 100), (100, 100, 100, 100)])   # one bar hits both
    t = simulate_brackets(both, sig(3, 0, 1), dist(3), rr=1.5, cost_bps=0)
    assert t.iloc[0]["reason"] == "stop"                                  # conservative
    flat = _bars([(99, 99, 99, 99), (100, 100.5, 99.5, 100.4), (100.4, 100.6, 99.9, 100.8), (100.8, 101, 100.5, 101)])
    t = simulate_brackets(flat, sig(4, 0, 1), dist(4), rr=1.5, max_hold=2, cost_bps=0)
    assert t.iloc[0]["reason"] == "time" and t.iloc[0]["R"] == pytest.approx((100.8 - 100) / 2)
    short = _bars([(99, 99, 99, 99), (100, 100.5, 96.5, 97), (97, 98, 96, 97)])  # short: target 97
    t = simulate_brackets(short, sig(3, 0, -1), dist(3), rr=1.5, cost_bps=0)
    assert t.iloc[0]["reason"] == "target" and t.iloc[0]["R"] == pytest.approx(1.5)


def test_costs_are_charged_in_r_units_and_tight_stops_hurt_more():
    from quantlab.rr import simulate_brackets
    n = 4
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    bars = _bars([(99, 99, 99, 99), (100, 104, 99.5, 103), (103, 104, 102, 103), (103, 104, 102, 103)])
    sig = pd.Series([1, 0, 0, 0], index=idx)
    wide = simulate_brackets(bars, sig, pd.Series(2.0, index=idx), 1.5, cost_bps=10)
    tight = simulate_brackets(bars, sig, pd.Series(0.5, index=idx), 1.5, cost_bps=10)
    assert wide.iloc[0]["R_gross"] - wide.iloc[0]["R"] == pytest.approx(2 * 10 / 1e4 * 100 / 2.0)
    assert (tight.iloc[0]["R_gross"] - tight.iloc[0]["R"]) == pytest.approx(4 * (wide.iloc[0]["R_gross"] - wide.iloc[0]["R"]))


def test_random_entries_have_no_gross_edge_and_negative_net_expectancy():
    from quantlab.rr import atr, r_stats, simulate_brackets
    p = random_walk_prices(6000, seed=80)
    df = pd.DataFrame({"open": p.shift(1).fillna(p.iloc[0]), "high": p * 1.004, "low": p * 0.996, "close": p})
    a = atr(df["high"], df["low"], df["close"], 14)
    means_g, means_n = [], []
    for seed in range(30):
        d = pd.Series(np.random.default_rng(seed).choice([-1.0, 1.0], len(df)), index=df.index)
        t = simulate_brackets(df, d, 2 * a, rr=1.5, max_hold=50, cost_bps=10)
        s = r_stats(t)
        means_g.append(s["expectancy_gross_R"]); means_n.append(s["expectancy_R"])
    assert abs(np.mean(means_g)) < 0.06                      # random direction: ~0 before costs
    assert np.mean(means_n) < np.mean(means_g)               # costs only subtract
    assert r_stats(t)["breakeven_win_rate_net"] > 0.4


def test_equity_and_account_simulation():
    from quantlab.rr import equity_curve, simulate_account
    eq = equity_curve([1.5, -1.0], 0.01)
    assert eq[0] == pytest.approx(1.015) and eq[1] == pytest.approx(1.015 * 0.99)
    R = np.array([1.5] * 45 + [-1.0] * 55)                    # 45% wins at 1.5R: positive edge
    sim = simulate_account(R, 0.01, n_sims=2000)
    assert sim["final_median"] > 0 and sim["prob_loss"] < 0.5
    bad = simulate_account(np.array([1.5] * 30 + [-1.0] * 70), 0.01, n_sims=2000)
    assert bad["final_median"] < 0
