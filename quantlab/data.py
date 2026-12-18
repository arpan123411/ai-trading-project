"""Data helpers: CSV loading and synthetic series for demos/tests."""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_prices_csv(path: str, date_col: str = "date", price_col: str = "close") -> pd.Series:
    df = pd.read_csv(path, parse_dates=[date_col]).sort_values(date_col)
    return df.set_index(date_col)[price_col].astype(float)


def _index(n: int) -> pd.DatetimeIndex:
    return pd.bdate_range("2015-01-01", periods=n)


def garch_returns(n: int = 2500, omega: float = 2e-6, alpha: float = 0.08, beta: float = 0.90,
                  drift: float = 0.0, seed: int | None = None) -> np.ndarray:
    """Returns with volatility clustering (a true GARCH(1,1) process)."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    s2 = omega / (1 - alpha - beta)
    out = np.empty(n)
    for t in range(n):
        e = np.sqrt(s2) * z[t]
        out[t] = drift + e
        s2 = omega + alpha * e ** 2 + beta * s2
    return out


def random_walk_prices(n: int = 2500, seed: int | None = None) -> pd.Series:
    """Prices with NO exploitable edge: any strategy 'working' here is luck."""
    r = garch_returns(n, seed=seed)
    return pd.Series(100 * np.cumprod(1 + r), index=_index(n), name="close")


def trending_prices(n: int = 2500, persistence: float = 0.985, drift: float = 0.0012,
                    vol: float = 0.010, seed: int | None = None) -> pd.Series:
    """Prices with a genuine, slowly-switching drift (bull/bear) that trend-following can catch."""
    rng = np.random.default_rng(seed)
    state = 1.0
    r = np.empty(n)
    for t in range(n):
        if rng.random() > persistence:
            state = -state
        r[t] = state * drift + vol * rng.standard_normal()
    return pd.Series(100 * np.cumprod(1 + r), index=_index(n), name="close")


def cointegrated_pair(n: int = 1500, beta: float = 1.2, kappa: float = 0.08,
                      spread_vol: float = 0.01, seed: int | None = None) -> tuple[pd.Series, pd.Series]:
    """Two price series sharing a random-walk factor with a mean-reverting spread."""
    rng = np.random.default_rng(seed)
    lx = np.log(100) + np.cumsum(0.0002 + 0.01 * rng.standard_normal(n))
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = (1 - kappa) * s[t - 1] + spread_vol * rng.standard_normal()
    ly = np.log(80) + beta * (lx - np.log(100)) + s
    idx = _index(n)
    return pd.Series(np.exp(ly), index=idx, name="y"), pd.Series(np.exp(lx), index=idx, name="x")
