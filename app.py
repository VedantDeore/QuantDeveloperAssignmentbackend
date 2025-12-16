"""
Quant Analytics Platform - Main FastAPI Application

Real-time trading analytics with Binance WebSocket data ingestion,
statistical analysis, and interactive visualization.
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from database import db
from cache import cache
from ingestion import ingestion
from routers import data_router, analytics_router, alerts_router, export_router, stream_router
from routers.alerts import check_alerts
from analytics import compute_price_stats

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# Background tasks
async def periodic_stats_update():
    """Update stats and check alerts every second."""
    while True:
        try:
            symbols = cache.get_active_symbols()
            for symbol in symbols:
                prices = cache.get_prices(symbol)
                tick_buffer = cache.tick_buffers.get(symbol)
                volumes = tick_buffer.get_volumes() if tick_buffer else None
                
                if len(prices) > 0:
                    stats = compute_price_stats(prices, volumes, symbol)
                    cache.update_stats(symbol, stats)
            
            # Only check alerts if database is connected
            if db.pool:
                await check_alerts()
        except Exception as e:
            logger.error(f"Stats update error: {e}")
        
        await asyncio.sleep(1)


async def periodic_db_persist():
    """Persist OHLC to database every minute."""
    persisted_counts = {}
    
    while True:
        try:
            await asyncio.sleep(60)
            
            # Skip if database not connected
            if not db.pool:
                continue
            
            symbols = cache.get_active_symbols()
            for symbol in symbols:
                ohlc_bars = cache.get_ohlc(symbol, '1m')
                last_idx = persisted_counts.get(symbol, 0)
                
                for bar in ohlc_bars[last_idx:]:
                    bar_copy = bar.copy()
                    bar_copy['symbol'] = symbol
                    bar_copy['timeframe'] = '1m'
                    await db.upsert_ohlc(bar_copy)
                
                persisted_counts[symbol] = len(ohlc_bars)
                logger.info(f"Persisted {len(ohlc_bars) - last_idx} bars for {symbol}")
                
        except Exception as e:
            logger.error(f"DB persist error: {e}")


async def periodic_spread_update():
    """Update spread analytics for symbol pairs."""
    from analytics import compute_spread_analytics
    
    while True:
        try:
            symbols = list(cache.get_active_symbols())
            if len(symbols) >= 2:
                for i, s1 in enumerate(symbols):
                    for s2 in symbols[i+1:]:
                        prices1 = cache.get_closes(s1, '1m')
                        prices2 = cache.get_closes(s2, '1m')
                        
                        if len(prices1) >= 20 and len(prices2) >= 20:
                            spread_data = compute_spread_analytics(
                                prices1, prices2, s1, s2, window=20
                            )
                            cache.update_spread(f"{s1}_{s2}", spread_data)
        except Exception as e:
            logger.error(f"Spread update error: {e}")
        
        await asyncio.sleep(5)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown handlers."""
    logger.info("Starting Quant Analytics Platform...")
    
    # Connect database
    try:
        await db.connect()
        logger.info("Database connected successfully")
    except Exception as e:
        logger.warning(f"Database connection failed: {e}. Running without persistence.")
    
    # Start Binance ingestion
    asyncio.create_task(ingestion.start())
    logger.info("Binance ingestion started")
    
    # Start background tasks
    asyncio.create_task(periodic_stats_update())
    asyncio.create_task(periodic_db_persist())
    asyncio.create_task(periodic_spread_update())
    logger.info("Background tasks started")
    
    yield
    
    # Shutdown
    logger.info("Shutting down...")
    await ingestion.stop()
    await db.disconnect()
    logger.info("Shutdown complete")


# Create FastAPI app
app = FastAPI(
    title="Quant Analytics Platform",
    description="Real-time trading analytics with statistical arbitrage tools",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(data_router)
app.include_router(analytics_router)
app.include_router(alerts_router)
app.include_router(export_router)
app.include_router(stream_router)


@app.get("/")
async def root():
    """Health check and status."""
    return {
        "name": "Quant Analytics Platform",
        "status": "running",
        "timestamp": datetime.now().isoformat(),
        "symbols": cache.get_active_symbols(),
        "connection_status": ingestion.get_connection_status()
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}


if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
