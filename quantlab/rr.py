"""Fixed-fractional risk with a stop and a reward:risk target (e.g. risk 1% to make 1.5%).

Every trade is sized so that hitting the stop loses ``risk_frac`` of equity (1R). The target sits
``rr`` times the stop distance away, so a win earns ``rr * risk_frac`` of equity. Outcomes are
measured in R multiples, which makes different signals, assets and timeframes comparable.

Break-even maths: with reward:risk = rr and ZERO costs, a strategy needs a win rate above
1 / (1 + rr). For rr = 1.5 that is 40%. Costs raise it, and tight stops make costs large in R.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def breakeven_win_rate(rr: float, cost_r: float = 0.0) -> float:
    """Win rate at which expectancy is zero: p*rr - (1-p)*1 - cost_r = 0  ->  p = (1+cost_r)/(1+rr)."""
    return (1.0 + cost_r) / (1.0 + rr)


def position_size(equity: float, entry: float, stop: float, risk_frac: float = 0.01,
                  max_leverage: float | None = None) -> dict:
    """Units to trade so that a stop-out loses ``risk_frac`` of equity.
    Notional / equity is the leverage this needs; ``max_leverage`` caps it (and then the risk is lower)."""
    dist = abs(entry - stop)
    if dist <= 0:
        raise ValueError("stop must differ from entry")
    units = equity * risk_frac / dist
    if max_leverage is not None:
        units = min(units, equity * max_leverage / entry)
    return {"units": units, "notional": units * entry, "leverage": units * entry / equity,
            "risk_at_stop": units * dist / equity}


def atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    """Average true range (simple mean of the last n true ranges; uses bar t and earlier)."""
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.rolling(n).mean()


def simulate_brackets(df: pd.DataFrame, direction: pd.Series, stop_dist: pd.Series, rr: float = 1.5,
                      max_hold: int = 100, cost_bps: float = 10.0) -> pd.DataFrame:
    """One position at a time. A signal at bar t's close is filled at bar t+1's OPEN.

    ``df`` needs open/high/low/close. ``direction``: +1 / -1 at signal bars, 0/NaN elsewhere.
    ``stop_dist``: price distance of the stop, known at signal time. If one bar touches both stop
    and target the STOP is assumed to fill first (conservative). Unresolved trades exit at the
    close after ``max_hold`` bars. ``cost_bps`` is charged per side on entry price.
    Returns one row per trade with the outcome in R (after costs).
    """
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    d = direction.reindex(df.index).fillna(0).to_numpy(float)
    sd = stop_dist.reindex(df.index).to_numpy(float)
    n = len(df)
    rows, i = [], 0
    while i < n - 2:
        if d[i] == 0 or not np.isfinite(sd[i]) or sd[i] <= 0:
            i += 1
            continue
        side, dist, e = d[i], sd[i], o[i + 1]
        stop, target = e - side * dist, e + side * rr * dist
        end = min(n, i + 1 + max_hold)
        hl, lo = h[i + 1:end], l[i + 1:end]
        hit_stop = (lo <= stop) if side > 0 else (hl >= stop)
        hit_tgt = (hl >= target) if side > 0 else (lo <= target)
        si = int(np.argmax(hit_stop)) if hit_stop.any() else None
        ti = int(np.argmax(hit_tgt)) if hit_tgt.any() else None
        if si is not None and (ti is None or si <= ti):
            j, r_gross, why = si, -1.0, "stop"
        elif ti is not None:
            j, r_gross, why = ti, rr, "target"
        else:
            j = len(hl) - 1
            r_gross, why = side * (c[i + 1 + j] - e) / dist, "time"
        cost_r = 2.0 * cost_bps / 1e4 * e / dist
        rows.append({"signal_time": df.index[i], "exit_time": df.index[i + 1 + j], "side": side,
                     "entry": e, "stop_pct": dist / e, "reason": why, "R_gross": r_gross, "R": r_gross - cost_r})
        i = i + 1 + j + 1          # next signal may be seen only after this trade closed
    return pd.DataFrame(rows)


def r_stats(trades: pd.DataFrame, rr: float = 1.5) -> dict:
    """Trade-level statistics in R."""
    R = trades["R"].to_numpy(float)
    n = len(R)
    if n == 0:
        return {"n": 0}
    wins, losses = R[R > 0], R[R <= 0]
    sd = R.std(ddof=1) if n > 1 else np.nan
    cost_r = float((trades["R_gross"] - trades["R"]).mean())
    return {
        "n": n, "win_rate": float(len(wins) / n),
        "breakeven_win_rate_gross": breakeven_win_rate(rr),
        "breakeven_win_rate_net": breakeven_win_rate(rr, cost_r),
        "avg_win_R": float(wins.mean()) if len(wins) else 0.0,
        "avg_loss_R": float(losses.mean()) if len(losses) else 0.0,
        "expectancy_R": float(R.mean()), "expectancy_gross_R": float(trades["R_gross"].mean()),
        "avg_cost_R": cost_r, "t_stat": float(R.mean() / (sd / np.sqrt(n))) if sd and sd > 0 else 0.0,
        "median_stop_pct": float(trades["stop_pct"].median()),
        "exit_reasons": trades["reason"].value_counts(normalize=True).round(3).to_dict(),
    }


def equity_curve(R, risk_frac: float = 0.01, start: float = 1.0) -> np.ndarray:
    """Compounded equity when each trade risks ``risk_frac`` of current equity."""
    return start * np.cumprod(1.0 + risk_frac * np.asarray(R, float))


def simulate_account(R, risk_frac: float = 0.01, n_trades: int | None = None, n_sims: int = 5000,
                     dd_levels=(0.10, 0.20, 0.30), seed: int | None = 0) -> dict:
    """Bootstrap the trade R multiples to see the spread of account outcomes at ``risk_frac`` per trade."""
    R = np.asarray(R, float)
    n = n_trades or len(R)
    rng = np.random.default_rng(seed)
    draws = rng.choice(R, size=(n_sims, n), replace=True)
    eq = np.cumprod(1.0 + risk_frac * draws, axis=1)
    peak = np.maximum.accumulate(np.maximum(eq, 1.0), axis=1)
    dd = (eq / peak - 1.0).min(axis=1)
    fin = eq[:, -1] - 1.0
    out = {"n_trades": n, "prob_loss": float(np.mean(fin < 0)),
           "final_p5": float(np.percentile(fin, 5)), "final_median": float(np.median(fin)),
           "final_p95": float(np.percentile(fin, 95)), "median_max_dd": float(np.median(dd))}
    for lv in dd_levels:
        out[f"prob_dd_worse_{int(lv * 100)}pct"] = float(np.mean(dd < -lv))
    return out
