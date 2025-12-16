"""
Mean-reversion backtest module.
Simple z-score based entry/exit strategy.
"""

import numpy as np
from typing import Dict, List
from datetime import datetime
from .spread import compute_spread, compute_zscore_series


def run_mean_reversion_backtest(
    prices1: np.ndarray,
    prices2: np.ndarray,
    symbol1: str,
    symbol2: str,
    entry_threshold: float = 2.0,
    exit_threshold: float = 0.0,
    window: int = 20,
    hedge_ratio: float = None
) -> Dict:
    """
    Run mean-reversion backtest on spread.
    
    Strategy:
    - Long when z-score < -entry_threshold
    - Short when z-score > entry_threshold  
    - Exit when z-score crosses exit_threshold
    """
    spread, hr = compute_spread(prices1, prices2, hedge_ratio)
    
    if len(spread) < window + 10:
        return {
            'symbol1': symbol1, 'symbol2': symbol2,
            'entry_threshold': entry_threshold, 'exit_threshold': exit_threshold,
            'total_trades': 0, 'winning_trades': 0, 'losing_trades': 0,
            'win_rate': 0, 'total_pnl': 0, 'trades': [], 'equity_curve': [],
            'timestamp': datetime.now()
        }
    
    zscore = compute_zscore_series(spread, window)
    
    position = 0
    entry_price = 0
    trades = []
    equity = [0]
    
    for i in range(window, len(spread)):
        z = zscore[i]
        current_spread = spread[i]
        
        if position == 0:
            if z < -entry_threshold:
                position = 1
                entry_price = current_spread
            elif z > entry_threshold:
                position = -1
                entry_price = current_spread
        elif position == 1 and z >= exit_threshold:
            pnl = current_spread - entry_price
            trades.append({'type': 'LONG', 'entry_z': round(zscore[i-1], 2), 
                          'exit_z': round(z, 2), 'pnl': round(pnl, 4)})
            equity.append(equity[-1] + pnl)
            position = 0
        elif position == -1 and z <= exit_threshold:
            pnl = entry_price - current_spread
            trades.append({'type': 'SHORT', 'entry_z': round(zscore[i-1], 2),
                          'exit_z': round(z, 2), 'pnl': round(pnl, 4)})
            equity.append(equity[-1] + pnl)
            position = 0
    
    winning = [t for t in trades if t['pnl'] > 0]
    
    return {
        'symbol1': symbol1, 'symbol2': symbol2,
        'entry_threshold': entry_threshold, 'exit_threshold': exit_threshold,
        'total_trades': len(trades),
        'winning_trades': len(winning),
        'losing_trades': len(trades) - len(winning),
        'win_rate': round(len(winning) / len(trades) * 100, 2) if trades else 0,
        'total_pnl': round(sum(t['pnl'] for t in trades), 4),
        'trades': trades[-20:],
        'equity_curve': [round(e, 4) for e in equity[-100:]],
        'timestamp': datetime.now()
    }
