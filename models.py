"""
Pydantic models for the Quant Analytics Platform.
Defines data structures for ticks, OHLC, alerts, and API responses.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Literal
from datetime import datetime
from enum import Enum


class TickData(BaseModel):
    """Single tick data point from exchange"""
    symbol: str
    timestamp: datetime
    price: float
    size: float
    
    class Config:
        json_encoders = {
            datetime: lambda v: v.isoformat()
        }


class OHLCData(BaseModel):
    """OHLC candlestick data"""
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: Optional[float] = None
    trades: Optional[int] = None
    timeframe: str = "1m"  # 1s, 1m, 5m


class PriceStats(BaseModel):
    """Price statistics for a symbol"""
    symbol: str
    mean: float
    std: float
    min: float
    max: float
    last: float
    change_pct: float
    vwap: float
    total_volume: float
    tick_count: int
    timestamp: datetime


class SpreadData(BaseModel):
    """Spread analytics between two symbols"""
    symbol1: str
    symbol2: str
    spread: float
    z_score: float
    hedge_ratio: float
    spread_mean: float
    spread_std: float
    half_life: Optional[float] = None
    timestamp: datetime


class RegressionResult(BaseModel):
    """Regression analysis result"""
    symbol1: str
    symbol2: str
    hedge_ratio: float
    intercept: float
    r_squared: float
    std_error: float
    regression_type: str  # OLS, Huber, TheilSen, Kalman
    confidence_interval: List[float] = []
    timestamp: datetime


class ADFResult(BaseModel):
    """Augmented Dickey-Fuller test result"""
    symbol: Optional[str] = None
    series_type: str  # price, spread, returns
    adf_statistic: float
    p_value: float
    critical_values: dict
    is_stationary: bool
    lags_used: int
    nobs: int
    timestamp: datetime


class CorrelationData(BaseModel):
    """Correlation matrix data"""
    symbols: List[str]
    matrix: List[List[float]]
    window: int
    timestamp: datetime


class AlertCondition(str, Enum):
    GREATER_THAN = ">"
    LESS_THAN = "<"
    EQUALS = "=="
    CROSSES_ABOVE = "crosses_above"
    CROSSES_BELOW = "crosses_below"


class Alert(BaseModel):
    """User-defined alert"""
    id: Optional[str] = None
    metric: str  # z_score, price, spread, etc.
    symbol: Optional[str] = None
    symbol1: Optional[str] = None
    symbol2: Optional[str] = None
    condition: AlertCondition
    threshold: float
    is_active: bool = True
    triggered: bool = False
    triggered_at: Optional[datetime] = None
    created_at: Optional[datetime] = None


class AlertCreate(BaseModel):
    """Alert creation request"""
    metric: str
    symbol: Optional[str] = None
    symbol1: Optional[str] = None
    symbol2: Optional[str] = None
    condition: AlertCondition
    threshold: float


class BacktestResult(BaseModel):
    """Mean-reversion backtest result"""
    symbol1: str
    symbol2: str
    entry_threshold: float
    exit_threshold: float
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate: float
    total_pnl: float
    sharpe_ratio: Optional[float] = None
    max_drawdown: Optional[float] = None
    trades: List[dict] = []
    equity_curve: List[float] = []
    timestamp: datetime


class TimeSeriesStats(BaseModel):
    """Time-series statistics table row"""
    timestamp: datetime
    symbol: str
    price: float
    returns: Optional[float] = None
    z_score: Optional[float] = None
    spread: Optional[float] = None
    volume: float
    vwap: Optional[float] = None


class UploadResponse(BaseModel):
    """Response for file upload"""
    success: bool
    message: str
    rows_processed: int
    symbol: Optional[str] = None


class StreamMessage(BaseModel):
    """Real-time stream message"""
    type: str  # tick, stats, alert, ohlc
    data: dict
    timestamp: datetime


class AnalyticsConfig(BaseModel):
    """Analytics configuration"""
    symbols: List[str] = ["btcusdt", "ethusdt"]
    timeframe: str = "1m"
    rolling_window: int = 20
    regression_type: str = "OLS"
    z_score_threshold: float = 2.0
