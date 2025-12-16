"""Data export endpoints - CSV downloads."""

from fastapi import APIRouter, Query
from fastapi.responses import StreamingResponse
import io
import csv
from datetime import datetime

from cache import cache
from database import db

router = APIRouter(prefix="/api/export", tags=["export"])


@router.get("/ticks")
async def export_ticks(symbol: str = Query(...), limit: int = Query(default=1000)):
    """Export ticks as CSV."""
    ticks = cache.get_ticks(symbol, limit)
    if not ticks and db.pool:
        ticks = await db.get_recent_ticks(symbol, limit)
    if not ticks:
        ticks = []
    
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=['symbol', 'timestamp', 'price', 'size'])
    writer.writeheader()
    for tick in ticks:
        writer.writerow({
            'symbol': tick['symbol'],
            'timestamp': tick['timestamp'].isoformat() if hasattr(tick['timestamp'], 'isoformat') else tick['timestamp'],
            'price': tick['price'],
            'size': tick['size']
        })
    
    output.seek(0)
    filename = f"ticks_{symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


@router.get("/ohlc")
async def export_ohlc(
    symbol: str = Query(...),
    timeframe: str = Query(default="1m"),
    limit: int = Query(default=500)
):
    """Export OHLC as CSV."""
    ohlc = cache.get_ohlc(symbol, timeframe, limit)
    if not ohlc and db.pool:
        ohlc = await db.get_ohlc(symbol, timeframe, limit)
    if not ohlc:
        ohlc = []
    
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'vwap'])
    writer.writeheader()
    for bar in ohlc:
        writer.writerow({
            'timestamp': bar['timestamp'].isoformat() if hasattr(bar['timestamp'], 'isoformat') else bar['timestamp'],
            'open': bar['open'], 'high': bar['high'], 'low': bar['low'],
            'close': bar['close'], 'volume': bar['volume'], 'vwap': bar.get('vwap', '')
        })
    
    output.seek(0)
    filename = f"ohlc_{symbol}_{timeframe}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


@router.get("/analytics")
async def export_analytics(symbol: str = Query(...)):
    """Export analytics snapshots as CSV."""
    snapshots = []
    if db.pool:
        snapshots = await db.get_analytics_snapshots(symbol, 1000)
    
    output = io.StringIO()
    fieldnames = ['timestamp', 'symbol', 'price', 'returns', 'z_score', 'spread', 'volume', 'vwap']
    writer = csv.DictWriter(output, fieldnames=fieldnames)
    writer.writeheader()
    
    for snap in snapshots:
        row = {k: snap.get(k, '') for k in fieldnames}
        if hasattr(row['timestamp'], 'isoformat'):
            row['timestamp'] = row['timestamp'].isoformat()
        writer.writerow(row)
    
    output.seek(0)
    filename = f"analytics_{symbol}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )
