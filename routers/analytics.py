"""Analytics endpoints - stats, spread, regression, correlation, ADF, backtest."""

from fastapi import APIRouter, Query
from typing import Optional
import numpy as np

from cache import cache
from analytics import (
    compute_price_stats, ols_regression, huber_regression,
    theilsen_regression, kalman_filter_hedge_ratio,
    compute_spread_analytics, adf_test, compute_half_life,
    compute_correlation_matrix, compute_rolling_correlation,
    run_mean_reversion_backtest
)

router = APIRouter(prefix="/api/analytics", tags=["analytics"])


@router.get("/stats")
async def get_stats(symbol: str = Query(...)):
    """Get price statistics for a symbol."""
    prices = cache.get_prices(symbol)
    tick_buffer = cache.tick_buffers.get(symbol.lower())
    volumes = tick_buffer.get_volumes() if tick_buffer else None
    
    if len(prices) == 0:
        return {"error": "No data available", "symbol": symbol}
    
    stats = compute_price_stats(prices, volumes, symbol)
    cache.update_stats(symbol, stats)
    return stats


@router.get("/spread")
async def get_spread(
    symbol1: str = Query(...),
    symbol2: str = Query(...),
    window: int = Query(default=20, ge=5, le=200),
    timeframe: str = Query(default="1m")
):
    """Get spread analytics between two symbols."""
    if timeframe == "tick":
        prices1 = cache.get_prices(symbol1)
        prices2 = cache.get_prices(symbol2)
    else:
        prices1 = cache.get_closes(symbol1, timeframe)
        prices2 = cache.get_closes(symbol2, timeframe)
    
    if len(prices1) < 10 or len(prices2) < 10:
        return {"error": "Insufficient data", "symbol1": symbol1, "symbol2": symbol2}
    
    result = compute_spread_analytics(prices1, prices2, symbol1, symbol2, window)
    cache.update_spread(f"{symbol1}_{symbol2}", result)
    return result


@router.get("/regression")
async def get_regression(
    symbol1: str = Query(...),
    symbol2: str = Query(...),
    regression_type: str = Query(default="OLS", regex="^(OLS|Huber|TheilSen|Kalman)$"),
    timeframe: str = Query(default="1m")
):
    """Get hedge ratio via regression."""
    prices1 = cache.get_closes(symbol1, timeframe) if timeframe != "tick" else cache.get_prices(symbol1)
    prices2 = cache.get_closes(symbol2, timeframe) if timeframe != "tick" else cache.get_prices(symbol2)
    
    if len(prices1) < 20 or len(prices2) < 20:
        return {"error": "Insufficient data"}
    
    min_len = min(len(prices1), len(prices2))
    p1, p2 = prices1[-min_len:], prices2[-min_len:]
    
    funcs = {'OLS': ols_regression, 'Huber': huber_regression,
             'TheilSen': theilsen_regression, 'Kalman': kalman_filter_hedge_ratio}
    result = funcs[regression_type](p1, p2)
    result.update({'symbol1': symbol1, 'symbol2': symbol2})
    return result


@router.get("/correlation")
async def get_correlation(window: int = Query(default=20, ge=5, le=200)):
    """Get correlation matrix for all active symbols."""
    symbols = cache.get_active_symbols()
    if len(symbols) < 2:
        return {"error": "Need at least 2 symbols", "symbols": symbols}
    
    price_dict = {s: cache.get_prices(s) for s in symbols}
    return compute_correlation_matrix(price_dict, window)


@router.get("/rolling-correlation")
async def get_rolling_correlation(
    symbol1: str = Query(...),
    symbol2: str = Query(...),
    window: int = Query(default=20)
):
    """Get rolling correlation between two symbols."""
    prices1, prices2 = cache.get_prices(symbol1), cache.get_prices(symbol2)
    rolling = compute_rolling_correlation(prices1, prices2, window)
    return {"symbol1": symbol1, "symbol2": symbol2, "window": window, "correlations": rolling}


@router.post("/adf")
async def run_adf_test(
    symbol: Optional[str] = Query(None),
    symbol1: Optional[str] = Query(None),
    symbol2: Optional[str] = Query(None),
    series_type: str = Query(default="spread")
):
    """Run ADF test on price or spread series."""
    if series_type == "spread" and symbol1 and symbol2:
        from analytics.spread import compute_spread
        p1, p2 = cache.get_prices(symbol1), cache.get_prices(symbol2)
        series, _ = compute_spread(p1, p2)
    elif symbol:
        series = cache.get_prices(symbol)
    else:
        return {"error": "Provide symbol or symbol1+symbol2"}
    
    if len(series) < 20:
        return {"error": "Insufficient data"}
    
    result = adf_test(series, series_type)
    result['half_life'] = compute_half_life(series)
    return result


@router.get("/backtest")
async def get_backtest(
    symbol1: str = Query(...),
    symbol2: str = Query(...),
    entry_threshold: float = Query(default=2.0),
    exit_threshold: float = Query(default=0.0),
    window: int = Query(default=20)
):
    """Run mean-reversion backtest."""
    prices1, prices2 = cache.get_prices(symbol1), cache.get_prices(symbol2)
    
    if len(prices1) < 50 or len(prices2) < 50:
        return {"error": "Need at least 50 data points"}
    
    return run_mean_reversion_backtest(
        prices1, prices2, symbol1, symbol2,
        entry_threshold, exit_threshold, window
    )
