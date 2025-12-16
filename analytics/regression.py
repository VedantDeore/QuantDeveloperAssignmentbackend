"""
Regression analysis for hedge ratio estimation.
Includes OLS, robust regression (Huber, Theil-Sen), and Kalman Filter.
"""

import numpy as np
from typing import Dict, Optional, Tuple
from datetime import datetime
import warnings


def ols_regression(y: np.ndarray, x: np.ndarray) -> Dict:
    """
    Ordinary Least Squares regression for hedge ratio.
    y = beta * x + alpha + epsilon
    
    Args:
        y: Dependent variable (e.g., ETH prices)
        x: Independent variable (e.g., BTC prices)
    
    Returns:
        Regression results dictionary
    """
    if len(y) < 3 or len(x) < 3 or len(y) != len(x):
        return {
            'hedge_ratio': 0,
            'intercept': 0,
            'r_squared': 0,
            'std_error': 0,
            'regression_type': 'OLS',
            'confidence_interval': [0, 0],
            'timestamp': datetime.now()
        }
    
    try:
        from statsmodels.api import OLS, add_constant
        
        X = add_constant(x)
        model = OLS(y, X).fit()
        
        # Confidence interval for hedge ratio (beta)
        conf_int = model.conf_int()[1].tolist() if len(model.conf_int()) > 1 else [0, 0]
        
        return {
            'hedge_ratio': round(float(model.params[1]), 6),
            'intercept': round(float(model.params[0]), 6),
            'r_squared': round(float(model.rsquared), 4),
            'std_error': round(float(model.bse[1]), 6),
            'regression_type': 'OLS',
            'confidence_interval': [round(conf_int[0], 6), round(conf_int[1], 6)],
            'timestamp': datetime.now()
        }
    except Exception as e:
        # Fallback to numpy implementation
        return _numpy_ols(y, x)


def _numpy_ols(y: np.ndarray, x: np.ndarray) -> Dict:
    """Fallback OLS using numpy polyfit"""
    try:
        coeffs = np.polyfit(x, y, 1)
        y_pred = coeffs[0] * x + coeffs[1]
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        return {
            'hedge_ratio': round(float(coeffs[0]), 6),
            'intercept': round(float(coeffs[1]), 6),
            'r_squared': round(float(r_squared), 4),
            'std_error': 0,
            'regression_type': 'OLS',
            'confidence_interval': [0, 0],
            'timestamp': datetime.now()
        }
    except:
        return {
            'hedge_ratio': 0,
            'intercept': 0,
            'r_squared': 0,
            'std_error': 0,
            'regression_type': 'OLS',
            'confidence_interval': [0, 0],
            'timestamp': datetime.now()
        }


def huber_regression(y: np.ndarray, x: np.ndarray, epsilon: float = 1.35) -> Dict:
    """
    Huber robust regression - less sensitive to outliers.
    
    Args:
        y: Dependent variable
        x: Independent variable
        epsilon: Huber epsilon (smaller = more robust)
    
    Returns:
        Regression results dictionary
    """
    if len(y) < 3 or len(x) < 3 or len(y) != len(x):
        return {
            'hedge_ratio': 0,
            'intercept': 0,
            'r_squared': 0,
            'std_error': 0,
            'regression_type': 'Huber',
            'confidence_interval': [0, 0],
            'timestamp': datetime.now()
        }
    
    try:
        from sklearn.linear_model import HuberRegressor
        
        X = x.reshape(-1, 1)
        model = HuberRegressor(epsilon=epsilon)
        model.fit(X, y)
        
        y_pred = model.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        return {
            'hedge_ratio': round(float(model.coef_[0]), 6),
            'intercept': round(float(model.intercept_), 6),
            'r_squared': round(float(r_squared), 4),
            'std_error': 0,
            'regression_type': 'Huber',
            'confidence_interval': [0, 0],
            'timestamp': datetime.now()
        }
    except Exception as e:
        return ols_regression(y, x)  # Fallback to OLS


def theilsen_regression(y: np.ndarray, x: np.ndarray) -> Dict:
    """
    Theil-Sen robust regression - median of all pairwise slopes.
    Very robust to up to 29.3% outliers.
    
    Args:
        y: Dependent variable
        x: Independent variable
    
    Returns:
        Regression results dictionary
    """
    if len(y) < 3 or len(x) < 3 or len(y) != len(x):
        return {
            'hedge_ratio': 0,
            'intercept': 0,
            'r_squared': 0,
            'std_error': 0,
            'regression_type': 'TheilSen',
            'confidence_interval': [0, 0],
            'timestamp': datetime.now()
        }
    
    try:
        from sklearn.linear_model import TheilSenRegressor
        
        X = x.reshape(-1, 1)
        # Limit sample size for performance
        max_samples = min(1000, len(x))
        model = TheilSenRegressor(random_state=42, max_subpopulation=max_samples)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit(X, y)
        
        y_pred = model.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
        return {
            'hedge_ratio': round(float(model.coef_[0]), 6),
            'intercept': round(float(model.intercept_), 6),
            'r_squared': round(float(r_squared), 4),
            'std_error': 0,
            'regression_type': 'TheilSen',
            'confidence_interval': [0, 0],
            'timestamp': datetime.now()
        }
    except Exception as e:
        return ols_regression(y, x)  # Fallback to OLS


class KalmanFilterHedgeRatio:
    """
    Kalman Filter for dynamic hedge ratio estimation.
    Allows the hedge ratio to evolve over time.
    """
    
    def __init__(self, delta: float = 1e-4, vw: float = 1e-3):
        """
        Initialize Kalman Filter.
        
        Args:
            delta: Process variance (how fast hedge ratio can change)
            vw: Observation noise variance
        """
        self.delta = delta
        self.vw = vw
        self.theta = np.zeros(2)  # [intercept, hedge_ratio]
        self.P = np.eye(2)  # Covariance matrix
        self.R = None  # Observation covariance (updated dynamically)
        self.initialized = False
        self.hedge_ratios = []
        self.intercepts = []
    
    def update(self, y: float, x: float) -> Tuple[float, float]:
        """
        Update Kalman filter with new observation.
        
        Args:
            y: Dependent variable observation
            x: Independent variable observation
        
        Returns:
            Current hedge ratio and intercept estimates
        """
        F = np.array([1.0, x])  # Observation vector
        
        if not self.initialized:
            self.theta = np.array([y, 0.0])  # Initialize with first y
            self.R = np.var([y]) if hasattr(y, '__len__') else 1.0
            self.initialized = True
        
        # Prediction step
        Q = np.eye(2) * self.delta  # Process noise
        self.P = self.P + Q
        
        # Update step
        y_pred = np.dot(F, self.theta)
        e = y - y_pred  # Prediction error
        
        S = np.dot(np.dot(F, self.P), F.T) + self.vw  # Innovation covariance
        K = np.dot(self.P, F.T) / S  # Kalman gain
        
        self.theta = self.theta + K * e
        self.P = self.P - np.outer(K, np.dot(F, self.P))
        
        # Store history
        self.hedge_ratios.append(float(self.theta[1]))
        self.intercepts.append(float(self.theta[0]))
        
        return float(self.theta[1]), float(self.theta[0])
    
    def get_current_estimate(self) -> Dict:
        """Get current hedge ratio estimate"""
        return {
            'hedge_ratio': round(float(self.theta[1]), 6),
            'intercept': round(float(self.theta[0]), 6),
            'hedge_ratio_std': round(float(np.sqrt(self.P[1, 1])), 6),
            'timestamps_processed': len(self.hedge_ratios)
        }


def kalman_filter_hedge_ratio(
    y: np.ndarray, 
    x: np.ndarray,
    delta: float = 1e-4,
    vw: float = 1e-3
) -> Dict:
    """
    Estimate dynamic hedge ratio using Kalman Filter.
    
    Args:
        y: Dependent variable array
        x: Independent variable array
        delta: Process variance
        vw: Observation noise variance
    
    Returns:
        Regression results with hedge ratio history
    """
    if len(y) < 3 or len(x) < 3 or len(y) != len(x):
        return {
            'hedge_ratio': 0,
            'intercept': 0,
            'r_squared': 0,
            'std_error': 0,
            'regression_type': 'Kalman',
            'confidence_interval': [0, 0],
            'hedge_ratio_history': [],
            'timestamp': datetime.now()
        }
    
    kf = KalmanFilterHedgeRatio(delta=delta, vw=vw)
    
    for i in range(len(y)):
        kf.update(y[i], x[i])
    
    # Calculate R-squared using final hedge ratio
    y_pred = kf.theta[0] + kf.theta[1] * x
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    
    return {
        'hedge_ratio': round(float(kf.theta[1]), 6),
        'intercept': round(float(kf.theta[0]), 6),
        'r_squared': round(float(r_squared), 4),
        'std_error': round(float(np.sqrt(kf.P[1, 1])), 6),
        'regression_type': 'Kalman',
        'confidence_interval': [
            round(float(kf.theta[1] - 2 * np.sqrt(kf.P[1, 1])), 6),
            round(float(kf.theta[1] + 2 * np.sqrt(kf.P[1, 1])), 6)
        ],
        'hedge_ratio_history': [round(h, 6) for h in kf.hedge_ratios[-100:]],  # Last 100
        'timestamp': datetime.now()
    }


def get_regression_by_type(
    y: np.ndarray, 
    x: np.ndarray, 
    regression_type: str = "OLS"
) -> Dict:
    """
    Get regression results by type.
    
    Args:
        y: Dependent variable
        x: Independent variable
        regression_type: One of OLS, Huber, TheilSen, Kalman
    
    Returns:
        Regression results dictionary
    """
    regression_funcs = {
        'OLS': ols_regression,
        'Huber': huber_regression,
        'TheilSen': theilsen_regression,
        'Kalman': kalman_filter_hedge_ratio
    }
    
    func = regression_funcs.get(regression_type, ols_regression)
    return func(y, x)
