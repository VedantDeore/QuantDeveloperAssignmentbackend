"""
Analytics package initialization.
Exports all analytics functions for easy access.
"""

from .statistics import compute_price_stats, compute_returns, compute_volatility
from .regression import (
    ols_regression, 
    huber_regression, 
    theilsen_regression,
    kalman_filter_hedge_ratio
)
from .spread import compute_spread, compute_zscore, generate_signals, compute_spread_analytics
from .stationarity import adf_test, compute_half_life
from .correlation import compute_correlation_matrix, compute_rolling_correlation
from .backtest import run_mean_reversion_backtest

__all__ = [
    'compute_price_stats',
    'compute_returns',
    'compute_volatility',
    'ols_regression',
    'huber_regression',
    'theilsen_regression',
    'kalman_filter_hedge_ratio',
    'compute_spread',
    'compute_zscore',
    'generate_signals',
    'compute_spread_analytics',
    'adf_test',
    'compute_half_life',
    'compute_correlation_matrix',
    'compute_rolling_correlation',
    'run_mean_reversion_backtest'
]
