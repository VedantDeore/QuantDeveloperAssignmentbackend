"""
Price statistics computation.
Calculates basic and advanced price metrics.
"""

import numpy as np
from typing import Dict, List, Optional
from datetime import datetime


def compute_price_stats(
    prices: np.ndarray,
    volumes: np.ndarray = None,
    symbol: str = ""
) -> Dict:
    """
    Compute comprehensive price statistics.
    
    Args:
        prices: Array of prices
        volumes: Array of volumes (optional for VWAP)
        symbol: Symbol name for labeling
    
    Returns:
        Dictionary with price statistics
    """
    if len(prices) == 0:
        return {
            'symbol': symbol,
            'mean': 0,
            'std': 0,
            'min': 0,
            'max': 0,
            'last': 0,
            'change_pct': 0,
            'vwap': 0,
            'total_volume': 0,
            'tick_count': 0,
            'timestamp': datetime.now()
        }
    
    # Basic statistics
    mean = float(np.mean(prices))
    std = float(np.std(prices)) if len(prices) > 1 else 0
    min_price = float(np.min(prices))
    max_price = float(np.max(prices))
    last = float(prices[-1])
    first = float(prices[0])
    
    # Price change percentage
    change_pct = ((last - first) / first * 100) if first != 0 else 0
    
    # VWAP calculation
    if volumes is not None and len(volumes) == len(prices) and np.sum(volumes) > 0:
        vwap = float(np.sum(prices * volumes) / np.sum(volumes))
        total_volume = float(np.sum(volumes))
    else:
        vwap = mean
        total_volume = 0
    
    return {
        'symbol': symbol,
        'mean': round(mean, 6),
        'std': round(std, 6),
        'min': round(min_price, 6),
        'max': round(max_price, 6),
        'last': round(last, 6),
        'change_pct': round(change_pct, 4),
        'vwap': round(vwap, 6),
        'total_volume': round(total_volume, 4),
        'tick_count': len(prices),
        'timestamp': datetime.now()
    }


def compute_returns(prices: np.ndarray, log_returns: bool = True) -> np.ndarray:
    """
    Compute returns from price series.
    
    Args:
        prices: Array of prices
        log_returns: If True, compute log returns; else simple returns
    
    Returns:
        Array of returns (length = len(prices) - 1)
    """
    if len(prices) < 2:
        return np.array([])
    
    prices = np.array(prices, dtype=float)
    
    if log_returns:
        returns = np.diff(np.log(prices))
    else:
        returns = np.diff(prices) / prices[:-1]
    
    return returns


def compute_volatility(
    prices: np.ndarray,
    window: int = 20,
    annualize: bool = False,
    periods_per_year: int = 252 * 24 * 60  # Minutes per year
) -> Dict:
    """
    Compute volatility metrics.
    
    Args:
        prices: Array of prices
        window: Rolling window size
        annualize: Whether to annualize volatility
        periods_per_year: Number of periods in a year
    
    Returns:
        Dictionary with volatility metrics
    """
    if len(prices) < 2:
        return {
            'realized_vol': 0,
            'rolling_vol': [],
            'high_low_vol': 0
        }
    
    returns = compute_returns(prices)
    
    # Realized volatility
    realized_vol = float(np.std(returns))
    if annualize:
        realized_vol *= np.sqrt(periods_per_year)
    
    # Rolling volatility
    rolling_vol = []
    if len(returns) >= window:
        for i in range(window, len(returns) + 1):
            vol = float(np.std(returns[i-window:i]))
            if annualize:
                vol *= np.sqrt(periods_per_year)
            rolling_vol.append(vol)
    
    # Parkinson high-low volatility (if we had high/low data)
    high_low_vol = realized_vol  # Fallback to realized
    
    return {
        'realized_vol': round(realized_vol, 8),
        'rolling_vol': [round(v, 8) for v in rolling_vol],
        'high_low_vol': round(high_low_vol, 8)
    }


def compute_momentum(prices: np.ndarray, periods: List[int] = [5, 10, 20]) -> Dict:
    """
    Compute momentum indicators.
    
    Args:
        prices: Array of prices
        periods: List of lookback periods
    
    Returns:
        Dictionary with momentum values for each period
    """
    result = {}
    
    for period in periods:
        if len(prices) > period:
            momentum = (prices[-1] / prices[-period - 1] - 1) * 100
            result[f'momentum_{period}'] = round(float(momentum), 4)
        else:
            result[f'momentum_{period}'] = None
    
    return result


def compute_rsi(prices: np.ndarray, period: int = 14) -> Optional[float]:
    """
    Compute Relative Strength Index (RSI).
    
    Args:
        prices: Array of prices
        period: RSI period
    
    Returns:
        RSI value (0-100)
    """
    if len(prices) < period + 1:
        return None
    
    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    
    avg_gain = np.mean(gains[-period:])
    avg_loss = np.mean(losses[-period:])
    
    if avg_loss == 0:
        return 100.0
    
    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    
    return round(float(rsi), 2)
