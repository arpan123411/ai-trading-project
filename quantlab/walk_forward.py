"""Walk-forward optimisation and simple out-of-sample validation."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np
import pandas as pd

from .backtest import backtest
from .metrics import sharpe_ratio


def param_combos(param_grid: dict) -> list[dict]:
    keys = list(param_grid)
    return [dict(zip(keys, v)) for v in itertools.product(*param_grid.values())]


def walk_forward_splits(n: int, train: int, test: int, step: int | None = None
                        ) -> Iterator[tuple[slice, slice]]:
    """Rolling (train, test) index windows. Test windows never overlap by default."""
    step = step or test
    start = 0
    while start + train + test <= n:
        yield slice(start, start + train), slice(start + train, start + train + test)
        start += step


@dataclass
class WalkForwardResult:
    oos_returns: pd.Series
    windows: list[dict] = field(default_factory=list)

    @property
    def oos_sharpe(self) -> float:
        return sharpe_ratio(self.oos_returns)

    @property
    def mean_in_sample_sharpe(self) -> float:
        return float(np.mean([w["in_sample_score"] for w in self.windows])) if self.windows else 0.0


def all_param_returns(prices, strategy: Callable, param_grid: dict, cost_bps: float = 0.0
                      ) -> tuple[list[dict], list[pd.Series]]:
    """Backtest every parameter combination over the full history.

    Valid for walk-forward because ``strategy`` is causal: the position at
    ``t`` depends only on data up to ``t``, so slicing the resulting return
    series into train/test windows leaks nothing from the future.
    """
    prices = pd.Series(prices, dtype=float)
    combos = param_combos(param_grid)
    rets = [backtest(prices, strategy(prices, **p), cost_bps) for p in combos]
    return combos, rets


def walk_forward_from_returns(combos: list[dict], rets: list[pd.Series], train: int, test: int,
                              step: int | None = None, metric: Callable = sharpe_ratio) -> WalkForwardResult:
    """Walk-forward selection over precomputed per-config return series (all same index)."""
    index = rets[0].index
    pieces, windows = [], []
    for tr, te in walk_forward_splits(len(index), train, test, step):
        scores = np.array([metric(r.iloc[tr]) for r in rets])
        best = int(np.argmax(scores))
        oos = rets[best].iloc[te]
        pieces.append(oos)
        windows.append({
            "train_end": index[tr.stop - 1],
            "test_end": index[te.stop - 1],
            "params": combos[best],
            "in_sample_score": float(scores[best]),
            "oos_score": float(metric(oos)),
        })
    if not pieces:
        raise ValueError("series too short for the requested train/test windows")
    return WalkForwardResult(pd.concat(pieces), windows)


def walk_forward_optimize(prices, strategy: Callable, param_grid: dict, train: int, test: int,
                          step: int | None = None, metric: Callable = sharpe_ratio,
                          cost_bps: float = 0.0) -> WalkForwardResult:
    """Pick the best parameters on each train window, trade them on the next test window."""
    combos, rets = all_param_returns(prices, strategy, param_grid, cost_bps)
    return walk_forward_from_returns(combos, rets, train, test, step, metric)


def oos_from_returns(combos: list[dict], rets: list[pd.Series], split: float = 0.7,
                     metric: Callable = sharpe_ratio) -> dict:
    """Choose on the first ``split`` of precomputed return series, score once on the rest."""
    cut = int(len(rets[0]) * split)
    scores = np.array([metric(r.iloc[:cut]) for r in rets])
    best = int(np.argmax(scores))
    is_score = float(scores[best])
    oos_score = float(metric(rets[best].iloc[cut:]))
    degradation = 1.0 - oos_score / is_score if is_score > 0 else float("nan")
    return {"params": combos[best], "in_sample": is_score, "out_of_sample": oos_score,
            "degradation": float(degradation), "split_index": cut}


def out_of_sample_validation(prices, strategy: Callable, param_grid: dict, split: float = 0.7,
                             metric: Callable = sharpe_ratio, cost_bps: float = 0.0) -> dict:
    """Choose parameters on the first ``split`` of the data, score once on the rest.

    ``degradation`` = 1 - OOS/IS. Near 0: the edge held up. Near or above 1:
    the in-sample result was overfitting.
    """
    combos, rets = all_param_returns(prices, strategy, param_grid, cost_bps)
    return oos_from_returns(combos, rets, split, metric)
