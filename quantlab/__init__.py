"""quantlab: tools for testing whether a trading strategy is real or just lucky."""
from .backtest import backtest, sma_crossover
from .bootstrap import bootstrap_ci, bootstrap_distribution
from .hypothesis import mean_return_ttest, position_permutation_test
from .kelly import kelly_binary, kelly_from_returns
from .metrics import max_drawdown, sharpe_ratio, sortino_ratio
from .monte_carlo import monte_carlo_equity, simulate_gbm
from .multiple_testing import (benjamini_hochberg, bonferroni, deflated_sharpe_ratio,
                               expected_max_sharpe, holm, probabilistic_sharpe_ratio)
from .regimes import causal_vol_regime, detect_regimes
from .stat_arb import engle_granger, pairs_backtest
from .validate import format_report, validate_strategy
from .volatility import ewma_volatility, fit_garch11, volatility_clustering_test
from .walk_forward import out_of_sample_validation, walk_forward_optimize

__all__ = [n for n in dir() if not n.startswith("_")]
