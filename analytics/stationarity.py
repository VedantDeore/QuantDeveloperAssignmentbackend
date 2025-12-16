"""
Stationarity tests and half-life computation.
Implements ADF test and mean-reversion half-life.
"""

import numpy as np
from typing import Dict, Optional
from datetime import datetime


def adf_test(
    series: np.ndarray,
    series_type: str = "spread",
    max_lags: Optional[int] = None
) -> Dict:
    """
    Augmented Dickey-Fuller test for stationarity.
    
    H0: Series has a unit root (non-stationary)
    H1: Series is stationary
    
    If p-value < 0.05, reject H0 and conclude series is stationary.
    
    Args:
        series: Time series to test
        series_type: Description (price, spread, returns)
        max_lags: Maximum number of lags to include
    
    Returns:
        ADF test results dictionary
    """
    if len(series) < 20:
        return {
            'series_type': series_type,
            'adf_statistic': 0,
            'p_value': 1.0,
            'critical_values': {},
            'is_stationary': False,
            'lags_used': 0,
            'nobs': len(series),
            'timestamp': datetime.now()
        }
    
    try:
        from statsmodels.tsa.stattools import adfuller
        
        result = adfuller(series, maxlag=max_lags, autolag='AIC')
        
        adf_stat = float(result[0])
        p_value = float(result[1])
        lags_used = int(result[2])
        nobs = int(result[3])
        critical_values = {k: float(v) for k, v in result[4].items()}
        
        # Series is stationary if we can reject H0 at 5% significance
        is_stationary = p_value < 0.05
        
        return {
            'series_type': series_type,
            'adf_statistic': round(adf_stat, 4),
            'p_value': round(p_value, 4),
            'critical_values': critical_values,
            'is_stationary': is_stationary,
            'lags_used': lags_used,
            'nobs': nobs,
            'timestamp': datetime.now()
        }
    except Exception as e:
        return {
            'series_type': series_type,
            'adf_statistic': 0,
            'p_value': 1.0,
            'critical_values': {},
            'is_stationary': False,
            'lags_used': 0,
            'nobs': len(series),
            'error': str(e),
            'timestamp': datetime.now()
        }


def compute_half_life(series: np.ndarray) -> Optional[float]:
    """
    Compute mean-reversion half-life using Ornstein-Uhlenbeck process.
    
    The OU process is: dX = theta * (mu - X) * dt + sigma * dW
    Half-life is: ln(2) / theta
    
    We estimate theta by regressing: X(t) - X(t-1) on X(t-1)
    
    Args:
        series: Mean-reverting time series (e.g., spread)
    
    Returns:
        Half-life in periods, or None if invalid
    """
    if len(series) < 10:
        return None
    
    try:
        # Lag the series
        y = np.diff(series)  # X(t) - X(t-1)
        x = series[:-1]  # X(t-1)
        
        # Simple OLS: y = theta * x + intercept
        # We want the coefficient on x (which should be negative for mean reversion)
        x_mean = np.mean(x)
        y_mean = np.mean(y)
        
        numerator = np.sum((x - x_mean) * (y - y_mean))
        denominator = np.sum((x - x_mean) ** 2)
        
        if denominator == 0:
            return None
        
        theta = -numerator / denominator  # Negative because we expect negative coefficient
        
        if theta <= 0:
            return None  # Not mean-reverting
        
        half_life = np.log(2) / theta
        
        # Sanity check: half-life should be positive and reasonable
        if half_life <= 0 or half_life > len(series) * 10:
            return None
        
        return float(half_life)
        
    except Exception:
        return None


def hurst_exponent(series: np.ndarray, max_lag: int = 20) -> Optional[float]:
    """
    Compute Hurst exponent to measure long-range dependence.
    
    H < 0.5: Mean-reverting (anti-persistent)
    H = 0.5: Random walk
    H > 0.5: Trending (persistent)
    
    Uses the R/S (rescaled range) method.
    
    Args:
        series: Time series
        max_lag: Maximum lag for R/S calculation
    
    Returns:
        Hurst exponent or None if calculation fails
    """
    if len(series) < max_lag * 2:
        return None
    
    try:
        lags = range(2, min(max_lag, len(series) // 2))
        rs_values = []
        
        for lag in lags:
            # Split series into subseries of length 'lag'
            subseries_count = len(series) // lag
            rs_lag = []
            
            for i in range(subseries_count):
                subseries = series[i * lag:(i + 1) * lag]
                
                # Calculate R/S for this subseries
                mean = np.mean(subseries)
                deviations = subseries - mean
                cumulative = np.cumsum(deviations)
                R = np.max(cumulative) - np.min(cumulative)
                S = np.std(subseries, ddof=1) if len(subseries) > 1 else 1
                
                if S > 0:
                    rs_lag.append(R / S)
            
            if rs_lag:
                rs_values.append((np.log(lag), np.log(np.mean(rs_lag))))
        
        if len(rs_values) < 3:
            return None
        
        # Linear regression on log-log plot
        x = np.array([r[0] for r in rs_values])
        y = np.array([r[1] for r in rs_values])
        
        coeffs = np.polyfit(x, y, 1)
        hurst = float(coeffs[0])
        
        # Hurst should be between 0 and 1
        return max(0.0, min(1.0, hurst))
        
    except Exception:
        return None


def check_cointegration(
    series1: np.ndarray,
    series2: np.ndarray
) -> Dict:
    """
    Test for cointegration between two series using Engle-Granger method.
    
    Two series are cointegrated if a linear combination of them is stationary.
    
    Args:
        series1: First time series
        series2: Second time series
    
    Returns:
        Cointegration test results
    """
    if len(series1) < 50 or len(series2) < 50:
        return {
            'is_cointegrated': False,
            'p_value': 1.0,
            'hedge_ratio': 0,
            'residual_adf': {},
            'error': 'Insufficient data'
        }
    
    min_len = min(len(series1), len(series2))
    s1 = series1[-min_len:]
    s2 = series2[-min_len:]
    
    try:
        # Step 1: OLS regression
        from .regression import ols_regression
        reg = ols_regression(s1, s2)
        hedge_ratio = reg['hedge_ratio']
        intercept = reg['intercept']
        
        # Step 2: Compute residuals
        residuals = s1 - (intercept + hedge_ratio * s2)
        
        # Step 3: ADF test on residuals
        adf_result = adf_test(residuals, series_type='residuals')
        
        # Cointegrated if residuals are stationary
        is_cointegrated = adf_result['is_stationary']
        
        return {
            'is_cointegrated': is_cointegrated,
            'p_value': adf_result['p_value'],
            'hedge_ratio': hedge_ratio,
            'intercept': intercept,
            'residual_adf': adf_result,
            'half_life': compute_half_life(residuals)
        }
        
    except Exception as e:
        return {
            'is_cointegrated': False,
            'p_value': 1.0,
            'hedge_ratio': 0,
            'residual_adf': {},
            'error': str(e)
        }
