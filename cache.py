"""
In-memory cache for real-time tick data and analytics.
Uses thread-safe collections for concurrent access.
"""

from collections import deque, defaultdict
from threading import Lock
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import numpy as np
from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)

# Maximum ticks to keep per symbol in memory
MAX_TICKS_PER_SYMBOL = 10000
# Maximum OHLC bars to keep per symbol/timeframe
MAX_OHLC_BARS = 500


@dataclass
class TickBuffer:
    """Thread-safe buffer for tick data"""
    ticks: deque = field(default_factory=lambda: deque(maxlen=MAX_TICKS_PER_SYMBOL))
    lock: Lock = field(default_factory=Lock)
    last_price: float = 0.0
    last_size: float = 0.0
    last_timestamp: Optional[datetime] = None
    
    def add(self, tick: Dict[str, Any]):
        with self.lock:
            self.ticks.append(tick)
            self.last_price = tick['price']
            self.last_size = tick['size']
            self.last_timestamp = tick['timestamp']
    
    def get_all(self) -> List[Dict]:
        with self.lock:
            return list(self.ticks)
    
    def get_recent(self, n: int = 100) -> List[Dict]:
        with self.lock:
            return list(self.ticks)[-n:]
    
    def get_prices(self, n: Optional[int] = None) -> np.ndarray:
        with self.lock:
            ticks = list(self.ticks) if n is None else list(self.ticks)[-n:]
            return np.array([t['price'] for t in ticks]) if ticks else np.array([])
    
    def get_volumes(self, n: Optional[int] = None) -> np.ndarray:
        with self.lock:
            ticks = list(self.ticks) if n is None else list(self.ticks)[-n:]
            return np.array([t['size'] for t in ticks]) if ticks else np.array([])


@dataclass
class OHLCBuffer:
    """Thread-safe buffer for OHLC data"""
    bars: deque = field(default_factory=lambda: deque(maxlen=MAX_OHLC_BARS))
    lock: Lock = field(default_factory=Lock)
    current_bar: Optional[Dict] = None
    
    def update_current(self, price: float, size: float, timestamp: datetime, timeframe: str):
        """Update current forming bar"""
        with self.lock:
            if self.current_bar is None:
                self.current_bar = {
                    'timestamp': self._floor_timestamp(timestamp, timeframe),
                    'open': price,
                    'high': price,
                    'low': price,
                    'close': price,
                    'volume': size,
                    'vwap_num': price * size,
                    'trades': 1
                }
            else:
                bar_ts = self._floor_timestamp(timestamp, timeframe)
                if bar_ts != self.current_bar['timestamp']:
                    # New bar - close current and start new
                    self.current_bar['vwap'] = (
                        self.current_bar['vwap_num'] / self.current_bar['volume']
                        if self.current_bar['volume'] > 0 else self.current_bar['close']
                    )
                    del self.current_bar['vwap_num']
                    self.bars.append(self.current_bar)
                    self.current_bar = {
                        'timestamp': bar_ts,
                        'open': price,
                        'high': price,
                        'low': price,
                        'close': price,
                        'volume': size,
                        'vwap_num': price * size,
                        'trades': 1
                    }
                else:
                    # Update current bar
                    self.current_bar['high'] = max(self.current_bar['high'], price)
                    self.current_bar['low'] = min(self.current_bar['low'], price)
                    self.current_bar['close'] = price
                    self.current_bar['volume'] += size
                    self.current_bar['vwap_num'] += price * size
                    self.current_bar['trades'] += 1
    
    def _floor_timestamp(self, ts: datetime, timeframe: str) -> datetime:
        """Floor timestamp to timeframe boundary"""
        if timeframe == '1s':
            return ts.replace(microsecond=0)
        elif timeframe == '1m':
            return ts.replace(second=0, microsecond=0)
        elif timeframe == '5m':
            minute = (ts.minute // 5) * 5
            return ts.replace(minute=minute, second=0, microsecond=0)
        return ts
    
    def get_bars(self, n: Optional[int] = None) -> List[Dict]:
        with self.lock:
            bars = list(self.bars)
            if self.current_bar:
                current = self.current_bar.copy()
                if 'vwap_num' in current:
                    current['vwap'] = (
                        current['vwap_num'] / current['volume']
                        if current['volume'] > 0 else current['close']
                    )
                    del current['vwap_num']
                bars.append(current)
            return bars[-n:] if n else bars
    
    def get_closes(self, n: Optional[int] = None) -> np.ndarray:
        bars = self.get_bars(n)
        return np.array([b['close'] for b in bars]) if bars else np.array([])


class DataCache:
    """Central cache for all real-time data"""
    
    def __init__(self):
        self.tick_buffers: Dict[str, TickBuffer] = defaultdict(TickBuffer)
        self.ohlc_buffers: Dict[str, Dict[str, OHLCBuffer]] = defaultdict(
            lambda: {'1s': OHLCBuffer(), '1m': OHLCBuffer(), '5m': OHLCBuffer()}
        )
        self.active_symbols: set = set()
        self.lock = Lock()
        
        # Analytics cache
        self.latest_stats: Dict[str, Dict] = {}
        self.latest_spreads: Dict[str, Dict] = {}
        self.latest_correlations: Dict[str, Any] = {}
        
        # Alert state tracking
        self.previous_values: Dict[str, float] = {}
        
        # Connected clients for SSE
        self.sse_clients: List[Any] = []
        
        logger.info("DataCache initialized")
    
    def add_tick(self, symbol: str, tick: Dict[str, Any]):
        """Add a tick and update OHLC bars"""
        symbol = symbol.lower()
        
        with self.lock:
            self.active_symbols.add(symbol)
        
        # Add to tick buffer
        self.tick_buffers[symbol].add(tick)
        
        # Update OHLC bars for all timeframes
        for timeframe in ['1s', '1m', '5m']:
            self.ohlc_buffers[symbol][timeframe].update_current(
                tick['price'], tick['size'], tick['timestamp'], timeframe
            )
    
    def get_ticks(self, symbol: str, n: Optional[int] = None) -> List[Dict]:
        """Get ticks for a symbol"""
        symbol = symbol.lower()
        if n:
            return self.tick_buffers[symbol].get_recent(n)
        return self.tick_buffers[symbol].get_all()
    
    def get_ohlc(self, symbol: str, timeframe: str = '1m', n: Optional[int] = None) -> List[Dict]:
        """Get OHLC bars for a symbol"""
        symbol = symbol.lower()
        return self.ohlc_buffers[symbol][timeframe].get_bars(n)
    
    def get_prices(self, symbol: str, n: Optional[int] = None) -> np.ndarray:
        """Get price array for a symbol"""
        return self.tick_buffers[symbol.lower()].get_prices(n)
    
    def get_closes(self, symbol: str, timeframe: str = '1m', n: Optional[int] = None) -> np.ndarray:
        """Get close prices from OHLC"""
        return self.ohlc_buffers[symbol.lower()][timeframe].get_closes(n)
    
    def get_last_price(self, symbol: str) -> Optional[float]:
        """Get last price for a symbol"""
        buffer = self.tick_buffers.get(symbol.lower())
        return buffer.last_price if buffer else None
    
    def get_active_symbols(self) -> List[str]:
        """Get list of active symbols"""
        with self.lock:
            return list(self.active_symbols)
    
    def get_tick_count(self, symbol: str) -> int:
        """Get tick count for a symbol"""
        return len(self.tick_buffers[symbol.lower()].ticks)
    
    def get_pending_ticks_for_db(self, symbol: str, since_count: int) -> List[Dict]:
        """Get ticks that haven't been persisted yet"""
        all_ticks = self.tick_buffers[symbol.lower()].get_all()
        return all_ticks[since_count:] if since_count < len(all_ticks) else []
    
    def update_stats(self, symbol: str, stats: Dict):
        """Update cached statistics"""
        self.latest_stats[symbol.lower()] = stats
    
    def get_stats(self, symbol: str) -> Optional[Dict]:
        """Get cached statistics"""
        return self.latest_stats.get(symbol.lower())
    
    def update_spread(self, key: str, spread_data: Dict):
        """Update cached spread data"""
        self.latest_spreads[key] = spread_data
    
    def get_spread(self, symbol1: str, symbol2: str) -> Optional[Dict]:
        """Get cached spread data"""
        key = f"{symbol1.lower()}_{symbol2.lower()}"
        return self.latest_spreads.get(key)


# Global cache instance
cache = DataCache()
