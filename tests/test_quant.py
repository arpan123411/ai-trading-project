import math

import numpy as np
import pytest

import quant as q


# ---------------------------------------------------------------- core formulas
def test_returns_and_drawdown():
    p = [100, 110, 99, 120, 90, 130]
    np.testing.assert_allclose(q.simple_returns(p)[:2], [0.1, -0.1])
    assert q.max_drawdown(p) == pytest.approx(-0.25)  # 120 -> 90


def test_black_scholes_textbook_value_and_put_call_parity():
    call = q.black_scholes(100, 100, 1, 0.05, 0.2, "call")
    put = q.black_scholes(100, 100, 1, 0.05, 0.2, "put")
    assert call == pytest.approx(10.4506, abs=1e-4)
    assert call - put == pytest.approx(100 - 100 * math.exp(-0.05), abs=1e-9)


def test_kelly():
    assert q.kelly_fraction(0.6, 1.0) == pytest.approx(0.2)
    assert q.kelly_fraction(0.4, 1.0) == 0.0  # negative edge: don't trade


# ---------------------------------------------------------------- sortino / VaR
def test_sortino_counts_only_downside():
    r = [0.02, -0.01, 0.03, -0.02, 0.01]
    downside = math.sqrt((0.01**2 + 0.02**2) / 5)
    expected = np.mean(r) / downside * math.sqrt(252)
    assert q.sortino_ratio(r) == pytest.approx(expected)
    assert q.sortino_ratio([0.01, 0.02]) == math.inf


def test_historical_var_and_cvar():
    r = np.arange(-50, 50) / 1000  # -5% .. +4.9%, evenly spaced
    var = q.value_at_risk(r, 0.95)
    assert var == pytest.approx(-np.quantile(r, 0.05))
    assert q.conditional_var(r, 0.95) >= var


def test_parametric_var_matches_normal_quantile():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0, 0.01, 200_000)
    assert q.value_at_risk(r, 0.95, "parametric") == pytest.approx(0.016449, rel=0.01)
    assert q.value_at_risk(r, 0.95, "historical") == pytest.approx(0.016449, rel=0.02)


# ---------------------------------------------------------------- indicators
def test_sma_and_ema():
    v = [1, 2, 3, 4, 5]
    np.testing.assert_allclose(q.sma(v, 3), [np.nan, np.nan, 2, 3, 4])
    # seed = mean(1,2,3) = 2, alpha = 0.5: 0.5*4 + 0.5*2 = 3, then 0.5*5 + 0.5*3 = 4
    np.testing.assert_allclose(q.ema(v, 3), [np.nan, np.nan, 2, 3, 4])


def test_rsi_extremes_and_known_value():
    assert q.rsi(np.arange(1, 30), 14)[-1] == 100.0  # only gains
    assert q.rsi(np.arange(30, 1, -1), 14)[-1] == 0.0  # only losses
    assert q.rsi([5] * 20, 14)[-1] == 50.0  # flat
    # period 2: gains [1,0], losses [0,1] -> seed avg 0.5/0.5 -> RSI 50
    out = q.rsi([10, 11, 10], 2)
    assert np.isnan(out[:2]).all() and out[2] == pytest.approx(50.0)


def test_atr_uses_gap_from_previous_close():
    high, low, close = [10, 15], [9, 14], [9.5, 14.5]
    # second bar gaps up: TR = max(1, |15-9.5|, |14-9.5|) = 5.5
    np.testing.assert_allclose(q.true_range(high, low, close), [1.0, 5.5])
    np.testing.assert_allclose(q.atr(high, low, close, 2), [np.nan, 3.25])


def test_bollinger_bands_and_percent_b():
    p = [1, 2, 3, 4, 5]
    lower, mid, upper = q.bollinger_bands(p, 5, 2.0)
    sd = np.std(p)
    assert mid[-1] == 3
    assert upper[-1] == pytest.approx(3 + 2 * sd)
    assert lower[-1] == pytest.approx(3 - 2 * sd)
    assert q.percent_b(p, 5)[-1] == pytest.approx((5 - lower[-1]) / (4 * sd))


def test_performance_summary_has_new_metrics():
    prices = q.simulate_gbm(100, 0.1, 0.2, 500, 1, seed=1)[0]
    s = q.performance_summary(prices)
    for key in ("sharpe", "sortino", "var_95", "cvar_95", "max_drawdown"):
        assert key in s
    assert s["cvar_95"] >= s["var_95"] > 0
