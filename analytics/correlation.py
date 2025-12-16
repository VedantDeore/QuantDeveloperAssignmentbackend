"""
Correlation analysis - Rolling correlation, correlation matrix, and cross-correlation.
"""

import numpy as np
from typing import Dict, List
from datetime import datetime


def compute_correlation_matrix(price_dict: Dict[str, np.ndarray], min_length: int = 20) -> Dict:
    """Compute correlation matrix between multiple symbols."""
    symbols = list(price_dict.keys())
    n = len(symbols)
    
    if n < 2:
        return {'symbols': symbols, 'matrix': [[1.0]] if n == 1 else [], 'window': 0, 'timestamp': datetime.now()}
    
    min_len = min(len(arr) for arr in price_dict.values())
    
    if min_len < min_length:
        matrix = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        return {'symbols': symbols, 'matrix': matrix, 'window': min_len, 'timestamp': datetime.now()}
    
    aligned = {s: arr[-min_len:] for s, arr in price_dict.items()}
    data_matrix = np.column_stack([aligned[s] for s in symbols])
    returns_matrix = np.diff(data_matrix, axis=0) / data_matrix[:-1]
    returns_matrix = np.nan_to_num(returns_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    corr_matrix = np.corrcoef(returns_matrix.T)
    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)
    
    return {
        'symbols': symbols,
        'matrix': [[round(float(corr_matrix[i][j]), 4) for j in range(n)] for i in range(n)],
        'window': min_len,
        'timestamp': datetime.now()
    }


def compute_rolling_correlation(series1: np.ndarray, series2: np.ndarray, window: int = 20) -> List[float]:
    """Compute rolling correlation between two series."""
    min_len = min(len(series1), len(series2))
    if min_len < window:
        return []
    
    s1, s2 = series1[-min_len:], series2[-min_len:]
    rolling_corr = []
    
    for i in range(window, min_len + 1):
        w1, w2 = s1[i-window:i], s2[i-window:i]
        mean1, mean2 = np.mean(w1), np.mean(w2)
        std1, std2 = np.std(w1), np.std(w2)
        
        if std1 > 0 and std2 > 0:
            corr = np.mean((w1 - mean1) * (w2 - mean2)) / (std1 * std2)
        else:
            corr = 0.0
        rolling_corr.append(round(float(corr), 4))
    
    return rolling_corr
