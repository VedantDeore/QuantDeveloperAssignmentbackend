"""
Database connection manager for Supabase PostgreSQL.
Uses asyncpg for async database operations with connection pooling.
"""

import asyncpg
import os
from typing import Optional, List, Dict, Any
from datetime import datetime
from dotenv import load_dotenv
import json
import logging

load_dotenv()

logger = logging.getLogger(__name__)


class Database:
    """Async PostgreSQL database manager for Supabase"""
    
    def __init__(self):
        self.pool: Optional[asyncpg.Pool] = None
        self.database_url = os.getenv("DATABASE_URL")
        
    async def connect(self):
        """Create connection pool"""
        if not self.database_url:
            logger.warning("DATABASE_URL not set - running without database")
            return
        
        try:
            # Supabase requires SSL
            import ssl
            ssl_context = ssl.create_default_context()
            ssl_context.check_hostname = False
            ssl_context.verify_mode = ssl.CERT_NONE
            
            self.pool = await asyncpg.create_pool(
                self.database_url,
                min_size=2,
                max_size=10,
                command_timeout=60,
                ssl=ssl_context
            )
            logger.info("Database connection pool created")
            await self._create_tables()
        except Exception as e:
            logger.warning(f"Database connection failed: {e}. Running without persistence.")
            self.pool = None
    
    async def disconnect(self):
        """Close connection pool"""
        if self.pool:
            await self.pool.close()
            logger.info("Database connection pool closed")
    
    async def _create_tables(self):
        """Create required tables if they don't exist"""
        async with self.pool.acquire() as conn:
            # Ticks table for raw tick data
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS ticks (
                    id SERIAL PRIMARY KEY,
                    symbol VARCHAR(20) NOT NULL,
                    timestamp TIMESTAMPTZ NOT NULL,
                    price DOUBLE PRECISION NOT NULL,
                    size DOUBLE PRECISION NOT NULL,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
                CREATE INDEX IF NOT EXISTS idx_ticks_symbol_time 
                ON ticks(symbol, timestamp DESC);
            """)
            
            # OHLC table for resampled data
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS ohlc (
                    id SERIAL PRIMARY KEY,
                    symbol VARCHAR(20) NOT NULL,
                    timestamp TIMESTAMPTZ NOT NULL,
                    timeframe VARCHAR(10) NOT NULL,
                    open DOUBLE PRECISION NOT NULL,
                    high DOUBLE PRECISION NOT NULL,
                    low DOUBLE PRECISION NOT NULL,
                    close DOUBLE PRECISION NOT NULL,
                    volume DOUBLE PRECISION NOT NULL,
                    vwap DOUBLE PRECISION,
                    trades INTEGER,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    UNIQUE(symbol, timestamp, timeframe)
                );
                CREATE INDEX IF NOT EXISTS idx_ohlc_symbol_time 
                ON ohlc(symbol, timeframe, timestamp DESC);
            """)
            
            # Alerts table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    id SERIAL PRIMARY KEY,
                    metric VARCHAR(50) NOT NULL,
                    symbol VARCHAR(20),
                    symbol1 VARCHAR(20),
                    symbol2 VARCHAR(20),
                    condition VARCHAR(20) NOT NULL,
                    threshold DOUBLE PRECISION NOT NULL,
                    is_active BOOLEAN DEFAULT TRUE,
                    triggered BOOLEAN DEFAULT FALSE,
                    triggered_at TIMESTAMPTZ,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
            """)
            
            # Analytics snapshots for time-series stats table
            await conn.execute("""
                CREATE TABLE IF NOT EXISTS analytics_snapshots (
                    id SERIAL PRIMARY KEY,
                    timestamp TIMESTAMPTZ NOT NULL,
                    symbol VARCHAR(20) NOT NULL,
                    price DOUBLE PRECISION NOT NULL,
                    returns DOUBLE PRECISION,
                    z_score DOUBLE PRECISION,
                    spread DOUBLE PRECISION,
                    volume DOUBLE PRECISION,
                    vwap DOUBLE PRECISION,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
                CREATE INDEX IF NOT EXISTS idx_analytics_symbol_time
                ON analytics_snapshots(symbol, timestamp DESC);
            """)
            
            logger.info("Database tables created/verified")
    
    # ============ TICK OPERATIONS ============
    
    async def insert_ticks(self, ticks: List[Dict[str, Any]]):
        """Bulk insert ticks"""
        if not ticks:
            return
        
        async with self.pool.acquire() as conn:
            await conn.executemany(
                """
                INSERT INTO ticks (symbol, timestamp, price, size)
                VALUES ($1, $2, $3, $4)
                """,
                [(t['symbol'], t['timestamp'], t['price'], t['size']) for t in ticks]
            )
    
    async def get_recent_ticks(self, symbol: str, limit: int = 1000) -> List[Dict]:
        """Get recent ticks for a symbol"""
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT symbol, timestamp, price, size 
                FROM ticks 
                WHERE symbol = $1 
                ORDER BY timestamp DESC 
                LIMIT $2
                """,
                symbol.lower(), limit
            )
            return [dict(r) for r in rows]
    
    # ============ OHLC OPERATIONS ============
    
    async def upsert_ohlc(self, ohlc_data: Dict[str, Any]):
        """Upsert OHLC data"""
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO ohlc (symbol, timestamp, timeframe, open, high, low, close, volume, vwap, trades)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                ON CONFLICT (symbol, timestamp, timeframe)
                DO UPDATE SET
                    high = GREATEST(ohlc.high, EXCLUDED.high),
                    low = LEAST(ohlc.low, EXCLUDED.low),
                    close = EXCLUDED.close,
                    volume = ohlc.volume + EXCLUDED.volume,
                    vwap = EXCLUDED.vwap,
                    trades = ohlc.trades + EXCLUDED.trades
                """,
                ohlc_data['symbol'], ohlc_data['timestamp'], ohlc_data['timeframe'],
                ohlc_data['open'], ohlc_data['high'], ohlc_data['low'], ohlc_data['close'],
                ohlc_data['volume'], ohlc_data.get('vwap'), ohlc_data.get('trades', 1)
            )
    
    async def bulk_insert_ohlc(self, ohlc_list: List[Dict[str, Any]]):
        """Bulk insert OHLC data (for uploads)"""
        if not ohlc_list:
            return
        
        async with self.pool.acquire() as conn:
            await conn.executemany(
                """
                INSERT INTO ohlc (symbol, timestamp, timeframe, open, high, low, close, volume, vwap, trades)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                ON CONFLICT (symbol, timestamp, timeframe) DO UPDATE SET
                    open = EXCLUDED.open,
                    high = EXCLUDED.high,
                    low = EXCLUDED.low,
                    close = EXCLUDED.close,
                    volume = EXCLUDED.volume,
                    vwap = EXCLUDED.vwap,
                    trades = EXCLUDED.trades
                """,
                [(d['symbol'], d['timestamp'], d['timeframe'], d['open'], d['high'], 
                  d['low'], d['close'], d['volume'], d.get('vwap'), d.get('trades', 1)) 
                 for d in ohlc_list]
            )
    
    async def get_ohlc(self, symbol: str, timeframe: str = "1m", limit: int = 500) -> List[Dict]:
        """Get OHLC data for a symbol"""
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT symbol, timestamp, timeframe, open, high, low, close, volume, vwap, trades
                FROM ohlc 
                WHERE symbol = $1 AND timeframe = $2
                ORDER BY timestamp DESC 
                LIMIT $3
                """,
                symbol.lower(), timeframe, limit
            )
            return [dict(r) for r in reversed(rows)]  # Return in chronological order
    
    # ============ ALERT OPERATIONS ============
    
    async def create_alert(self, alert: Dict[str, Any]) -> int:
        """Create a new alert"""
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO alerts (metric, symbol, symbol1, symbol2, condition, threshold)
                VALUES ($1, $2, $3, $4, $5, $6)
                RETURNING id
                """,
                alert['metric'], alert.get('symbol'), alert.get('symbol1'), 
                alert.get('symbol2'), alert['condition'], alert['threshold']
            )
            return row['id']
    
    async def get_alerts(self, active_only: bool = True) -> List[Dict]:
        """Get all alerts"""
        async with self.pool.acquire() as conn:
            if active_only:
                rows = await conn.fetch(
                    "SELECT * FROM alerts WHERE is_active = TRUE ORDER BY created_at DESC"
                )
            else:
                rows = await conn.fetch("SELECT * FROM alerts ORDER BY created_at DESC")
            return [dict(r) for r in rows]
    
    async def update_alert_triggered(self, alert_id: int, triggered: bool):
        """Update alert triggered status"""
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE alerts 
                SET triggered = $2, triggered_at = CASE WHEN $2 THEN NOW() ELSE NULL END
                WHERE id = $1
                """,
                alert_id, triggered
            )
    
    async def delete_alert(self, alert_id: int):
        """Delete an alert"""
        async with self.pool.acquire() as conn:
            await conn.execute("DELETE FROM alerts WHERE id = $1", alert_id)
    
    # ============ ANALYTICS SNAPSHOTS ============
    
    async def insert_analytics_snapshot(self, snapshot: Dict[str, Any]):
        """Insert analytics snapshot for time-series table"""
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO analytics_snapshots 
                (timestamp, symbol, price, returns, z_score, spread, volume, vwap)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                """,
                snapshot['timestamp'], snapshot['symbol'], snapshot['price'],
                snapshot.get('returns'), snapshot.get('z_score'), snapshot.get('spread'),
                snapshot['volume'], snapshot.get('vwap')
            )
    
    async def get_analytics_snapshots(self, symbol: str, limit: int = 100) -> List[Dict]:
        """Get analytics snapshots for time-series display"""
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT * FROM analytics_snapshots
                WHERE symbol = $1
                ORDER BY timestamp DESC
                LIMIT $2
                """,
                symbol.lower(), limit
            )
            return [dict(r) for r in reversed(rows)]


# Global database instance
db = Database()
