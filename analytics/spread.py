"""
Spread and Z-score calculations for pairs trading.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from .regression import ols_regression


def compute_spread(
    prices1: np.ndarray,
    prices2: np.ndarray,
    hedge_ratio: Optional[float] = None
) -> Tuple[np.ndarray, float]:
    """
    Compute spread between two price series.
    Spread = prices1 - hedge_ratio * prices2
    
    Args:
        prices1: First asset prices (e.g., ETH)
        prices2: Second asset prices (e.g., BTC)
        hedge_ratio: If None, compute via OLS
    
    Returns:
        Tuple of (spread array, hedge_ratio used)
    """
    if len(prices1) == 0 or len(prices2) == 0:
        return np.array([]), 0.0
    
    min_len = min(len(prices1), len(prices2))
    p1 = prices1[-min_len:]
    p2 = prices2[-min_len:]
    
    if hedge_ratio is None:
        reg = ols_regression(p1, p2)
        hedge_ratio = reg['hedge_ratio']
    
    spread = p1 - hedge_ratio * p2
    return spread, hedge_ratio


def compute_zscore(
    spread: np.ndarray,
    window: int = 20
) -> Tuple[float, float, float]:
    """
    Compute Z-score of spread.
    Z-score = (spread - rolling_mean) / rolling_std
    
    Args:
        spread: Spread array
        window: Rolling window for mean/std
    
    Returns:
        Tuple of (current z-score, spread mean, spread std)
    """
    if len(spread) < window:
        if len(spread) > 1:
            mean = float(np.mean(spread))
            std = float(np.std(spread))
            if std > 0:
                zscore = (spread[-1] - mean) / std
                return float(zscore), mean, std
        return 0.0, 0.0, 0.0
    
    # Use last 'window' observations for rolling mean/std
    rolling_mean = float(np.mean(spread[-window:]))
    rolling_std = float(np.std(spread[-window:]))
    
    if rolling_std == 0:
        return 0.0, rolling_mean, 0.0
    
    current_zscore = (spread[-1] - rolling_mean) / rolling_std
    
    return float(current_zscore), rolling_mean, rolling_std


def compute_zscore_series(
    spread: np.ndarray,
    window: int = 20
) -> np.ndarray:
    """
    Compute rolling Z-score series.
    
    Args:
        spread: Spread array
        window: Rolling window
    
    Returns:
        Z-score array
    """
    if len(spread) < window:
        return np.zeros(len(spread))
    
    zscore_series = np.zeros(len(spread))
    
    for i in range(window, len(spread) + 1):
        window_data = spread[i-window:i]
        mean = np.mean(window_data)
        std = np.std(window_data)
        if std > 0:
            zscore_series[i-1] = (spread[i-1] - mean) / std
    
    return zscore_series


def generate_signals(
    zscore: float,
    entry_threshold: float = 2.0,
    exit_threshold: float = 0.0,
    current_position: int = 0
) -> Dict:
    """
    Generate trading signals based on z-score.
    
    Mean reversion strategy:
    - Go long when z-score < -entry_threshold (spread is low, expect to rise)
    - Go short when z-score > entry_threshold (spread is high, expect to fall)
    - Exit when z-score crosses exit_threshold
    
    Args:
        zscore: Current z-score
        entry_threshold: Z-score threshold for entry
        exit_threshold: Z-score threshold for exit
        current_position: Current position (-1, 0, 1)
    
    Returns:
        Signal dictionary
    """
    signal = {
        'zscore': round(zscore, 4),
        'signal': 'HOLD',
        'action': None,
        'position': current_position,
        'reason': ''
    }
    
    if current_position == 0:
        # No position - look for entry
        if zscore < -entry_threshold:
            signal['signal'] = 'LONG'
            signal['action'] = 'BUY'
            signal['position'] = 1
            signal['reason'] = f'Z-score {zscore:.2f} < -{entry_threshold} (spread undervalued)'
        elif zscore > entry_threshold:
            signal['signal'] = 'SHORT'
            signal['action'] = 'SELL'
            signal['position'] = -1
            signal['reason'] = f'Z-score {zscore:.2f} > {entry_threshold} (spread overvalued)'
    
    elif current_position == 1:
        # Long position - look for exit
        if zscore >= exit_threshold:
            signal['signal'] = 'EXIT_LONG'
            signal['action'] = 'SELL'
            signal['position'] = 0
            signal['reason'] = f'Z-score {zscore:.2f} >= {exit_threshold} (mean reverted)'
    
    elif current_position == -1:
        # Short position - look for exit
        if zscore <= exit_threshold:
            signal['signal'] = 'EXIT_SHORT'
            signal['action'] = 'BUY'
            signal['position'] = 0
            signal['reason'] = f'Z-score {zscore:.2f} <= {exit_threshold} (mean reverted)'
    
    return signal


def compute_spread_analytics(
    prices1: np.ndarray,
    prices2: np.ndarray,
    symbol1: str,
    symbol2: str,
    window: int = 20,
    hedge_ratio: Optional[float] = None
) -> Dict:
    """
    Compute comprehensive spread analytics.
    
    Args:
        prices1: First asset prices
        prices2: Second asset prices
        symbol1: First symbol name
        symbol2: Second symbol name
        window: Rolling window for z-score
        hedge_ratio: Pre-computed hedge ratio (optional)
    
    Returns:
        Complete spread analytics dictionary
    """
    spread, hr = compute_spread(prices1, prices2, hedge_ratio)
    
    if len(spread) == 0:
        return {
            'symbol1': symbol1,
            'symbol2': symbol2,
            'spread': 0,
            'z_score': 0,
            'hedge_ratio': 0,
            'spread_mean': 0,
            'spread_std': 0,
            'half_life': None,
            'timestamp': datetime.now()
        }
    
    zscore, spread_mean, spread_std = compute_zscore(spread, window)
    
    # Compute half-life
    from .stationarity import compute_half_life
    half_life = compute_half_life(spread)
    
    return {
        'symbol1': symbol1,
        'symbol2': symbol2,
        'spread': round(float(spread[-1]), 6),
        'z_score': round(zscore, 4),
        'hedge_ratio': round(hr, 6),
        'spread_mean': round(spread_mean, 6),
        'spread_std': round(spread_std, 6),
        'half_life': round(half_life, 2) if half_life else None,
        'spread_series': [round(s, 6) for s in spread[-100:].tolist()],  # Last 100
        'zscore_series': [round(z, 4) for z in compute_zscore_series(spread, window)[-100:].tolist()],
        'timestamp': datetime.now()
    }
