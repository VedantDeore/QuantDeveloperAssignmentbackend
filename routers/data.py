"""Data endpoints - ticks, OHLC, upload."""

from fastapi import APIRouter, HTTPException, UploadFile, File, Query
from typing import List, Optional
import pandas as pd
import io
from datetime import datetime

from cache import cache
from database import db
from models import OHLCData, UploadResponse

router = APIRouter(prefix="/api", tags=["data"])


@router.get("/ticks/{symbol}")
async def get_ticks(symbol: str, limit: int = Query(default=100, le=1000)):
    """Get recent ticks for a symbol."""
    ticks = cache.get_ticks(symbol, limit)
    if not ticks and db.pool:
        db_ticks = await db.get_recent_ticks(symbol, limit)
        return {"symbol": symbol, "ticks": db_ticks, "source": "database"}
    return {"symbol": symbol, "ticks": ticks, "source": "cache", "count": len(ticks)}


@router.get("/ohlc/{symbol}")
async def get_ohlc(
    symbol: str, 
    timeframe: str = Query(default="1m", regex="^(1s|1m|5m)$"),
    limit: int = Query(default=100, le=500)
):
    """Get OHLC data for a symbol."""
    ohlc = cache.get_ohlc(symbol, timeframe, limit)
    if (not ohlc or len(ohlc) < 5) and db.pool:
        db_ohlc = await db.get_ohlc(symbol, timeframe, limit)
        if db_ohlc:
            return {"symbol": symbol, "timeframe": timeframe, "ohlc": db_ohlc, "source": "database"}
    return {"symbol": symbol, "timeframe": timeframe, "ohlc": ohlc, "source": "cache", "count": len(ohlc) if ohlc else 0}


@router.get("/symbols")
async def get_symbols():
    """Get list of active symbols."""
    from ingestion import ingestion
    return {
        "active": cache.get_active_symbols(),
        "configured": list(ingestion.symbols),
        "status": ingestion.get_connection_status()
    }


@router.post("/symbols/{symbol}")
async def add_symbol(symbol: str):
    """Add a symbol to track."""
    from ingestion import ingestion
    ingestion.add_symbol(symbol.lower())
    return {"message": f"Added {symbol}", "symbols": list(ingestion.symbols)}


@router.delete("/symbols/{symbol}")
async def remove_symbol(symbol: str):
    """Remove a symbol from tracking."""
    from ingestion import ingestion
    ingestion.remove_symbol(symbol.lower())
    return {"message": f"Removed {symbol}", "symbols": list(ingestion.symbols)}


@router.post("/upload/ohlc", response_model=UploadResponse)
async def upload_ohlc(
    file: UploadFile = File(...),
    symbol: str = Query(...),
    timeframe: str = Query(default="1m")
):
    """Upload OHLC data from CSV."""
    try:
        content = await file.read()
        df = pd.read_csv(io.BytesIO(content))
        
        required = ['timestamp', 'open', 'high', 'low', 'close', 'volume']
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise HTTPException(400, f"Missing columns: {missing}")
        
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['symbol'] = symbol.lower()
        df['timeframe'] = timeframe
        
        ohlc_list = df.to_dict('records')
        await db.bulk_insert_ohlc(ohlc_list)
        
        return UploadResponse(
            success=True, message=f"Uploaded {len(ohlc_list)} rows",
            rows_processed=len(ohlc_list), symbol=symbol
        )
    except Exception as e:
        raise HTTPException(400, str(e))
