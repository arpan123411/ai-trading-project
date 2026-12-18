"""Market regime detection."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ._stats import logsumexp


def fit_gaussian_mixture(x, k: int = 2, n_iter: int = 500, tol: float = 1e-9) -> dict:
    """1-D Gaussian mixture by EM, initialised by splitting on |x - median|.

    Splitting on magnitude (not value) means components start out as
    low-volatility vs high-volatility states, which is what regime work needs.
    """
    x = np.asarray(x, dtype=float)
    if x.size < 10 * k:
        raise ValueError("not enough observations for this many regimes")
    order = np.argsort(np.abs(x - np.median(x)))
    groups = np.array_split(order, k)
    mu = np.array([x[g].mean() for g in groups])
    var = np.array([max(x[g].var(), 1e-12) for g in groups])
    w = np.full(k, 1.0 / k)
    prev = -np.inf
    for _ in range(n_iter):
        logp = (np.log(w) - 0.5 * np.log(2 * np.pi * var)
                - 0.5 * (x[:, None] - mu) ** 2 / var)
        ll = logsumexp(logp, axis=1)
        resp = np.exp(logp - ll[:, None])
        nk = resp.sum(axis=0) + 1e-12
        w = nk / x.size
        mu = (resp * x[:, None]).sum(axis=0) / nk
        var = np.maximum((resp * (x[:, None] - mu) ** 2).sum(axis=0) / nk, 1e-12)
        total = ll.sum()
        if abs(total - prev) < tol * max(1.0, abs(total)):
            break
        prev = total
    return {"weights": w, "means": mu, "vars": var, "log_likelihood": float(total), "resp": resp}


def fit_gaussian_hmm(x, k: int = 2, n_iter: int = 200, tol: float = 1e-8) -> dict:
    """Gaussian hidden Markov model by Baum-Welch (EM), initialised from the mixture fit.

    Unlike the plain mixture, the HMM knows regimes *persist* (transition
    matrix ``A``), so an unusually quiet day inside a turbulent stretch is
    still labelled turbulent.
    Returns smoothed posteriors ``gamma`` (use all data) and filtered
    posteriors ``filtered`` (only past data up to each bar).
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    init = fit_gaussian_mixture(x, k)
    mu, var = init["means"].copy(), init["vars"].copy()
    A = np.full((k, k), 0.05 / max(k - 1, 1))
    np.fill_diagonal(A, 0.95)
    pi = np.full(k, 1.0 / k)
    prev = -np.inf
    for _ in range(n_iter):
        logB = -0.5 * np.log(2 * np.pi * var) - 0.5 * (x[:, None] - mu) ** 2 / var
        shift = logB.max(axis=1, keepdims=True)  # per-row scaling, cancels in normalisation
        B = np.exp(logB - shift)
        alpha = np.empty((n, k))
        c = np.empty(n)
        a = pi * B[0]
        c[0] = a.sum()
        alpha[0] = a / c[0]
        for t in range(1, n):
            a = (alpha[t - 1] @ A) * B[t]
            c[t] = a.sum()
            alpha[t] = a / c[t]
        beta = np.ones((n, k))
        for t in range(n - 2, -1, -1):
            beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi = (alpha[:-1, :, None] * A[None] * (B[1:] * beta[1:] / c[1:, None])[:, None, :]).sum(axis=0)
        A = xi / xi.sum(axis=1, keepdims=True)
        pi = gamma[0]
        nk = gamma.sum(axis=0) + 1e-12
        mu = (gamma * x[:, None]).sum(axis=0) / nk
        var = np.maximum((gamma * (x[:, None] - mu) ** 2).sum(axis=0) / nk, 1e-12)
        ll = float(np.sum(np.log(c)) + shift.sum())
        if abs(ll - prev) < tol * max(1.0, abs(ll)):
            break
        prev = ll
    return {"means": mu, "vars": var, "A": A, "pi": pi, "gamma": gamma,
            "filtered": alpha, "log_likelihood": ll}


def detect_regimes(returns, k: int = 2, method: str = "hmm") -> dict:
    """Label each bar with a volatility regime (0 = calmest ... k-1 = most volatile).

    method="hmm" (default) respects regime persistence; method="mixture" ignores
    time order. WARNING: parameters are fitted on the whole sample and labels
    come from smoothed posteriors, so they use information from the future.
    Good for analysis. For trading signals use ``causal_vol_regime``.
    """
    r = pd.Series(returns, dtype=float).dropna()
    x = r.to_numpy()
    if method == "hmm":
        fit = fit_gaussian_hmm(x, k)
        post = fit["gamma"]
    elif method == "mixture":
        fit = fit_gaussian_mixture(x, k)
        post = fit["resp"]
    else:
        raise ValueError("method must be 'hmm' or 'mixture'")
    rank = np.argsort(fit["vars"])
    remap = np.empty(k, dtype=int)
    remap[rank] = np.arange(k)
    labels = pd.Series(remap[np.argmax(post, axis=1)], index=r.index, name="regime")
    summary = pd.DataFrame({
        "share": [float(np.mean(labels == i)) for i in range(k)],
        "mean": fit["means"][rank],
        "vol": np.sqrt(fit["vars"][rank]),
    }, index=pd.RangeIndex(k, name="regime"))
    out = {"labels": labels, "summary": summary}
    if method == "hmm":
        A = fit["A"][np.ix_(rank, rank)]
        out["transition_matrix"] = A
        out["expected_duration_bars"] = 1.0 / (1.0 - np.diag(A))
    return out


def causal_vol_regime(returns, window: int = 20, min_history: int = 120) -> pd.Series:
    """Tradable regime flag: 1 if rolling vol exceeds its own *expanding* median, else 0.

    Uses only past data at every bar (no look-ahead). NaN until enough history.
    """
    r = pd.Series(returns, dtype=float)
    vol = r.rolling(window).std()
    med = vol.expanding(min_periods=min_history).median()
    out = (vol > med).astype(float)
    return out.where(med.notna())


def regime_performance(strategy_returns, labels) -> pd.DataFrame:
    """Strategy statistics split by regime label."""
    from .metrics import sharpe_ratio
    df = pd.DataFrame({"r": pd.Series(strategy_returns), "regime": pd.Series(labels)}).dropna()
    rows = []
    for reg, g in df.groupby("regime"):
        rows.append({"regime": reg, "bars": len(g), "mean": g["r"].mean(),
                     "vol": g["r"].std(), "sharpe": sharpe_ratio(g["r"])})
    return pd.DataFrame(rows).set_index("regime")
