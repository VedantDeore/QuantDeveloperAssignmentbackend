"""Server-Sent Events for real-time updates."""

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
import asyncio
import json
from datetime import datetime

from cache import cache

router = APIRouter(prefix="/api", tags=["stream"])


async def event_generator():
    """Generate SSE events with real-time data."""
    last_tick_counts = {}
    
    while True:
        try:
            symbols = cache.get_active_symbols()
            updates = []
            
            for symbol in symbols:
                current_count = cache.get_tick_count(symbol)
                last_count = last_tick_counts.get(symbol, 0)
                
                if current_count > last_count:
                    last_tick_counts[symbol] = current_count
                    
                    # Get latest tick
                    ticks = cache.get_ticks(symbol, 1)
                    if ticks:
                        updates.append({
                            'type': 'tick',
                            'symbol': symbol,
                            'data': ticks[-1]
                        })
                    
                    # Get cached stats
                    stats = cache.get_stats(symbol)
                    if stats:
                        updates.append({
                            'type': 'stats',
                            'symbol': symbol,
                            'data': stats
                        })
            
            # Check for spread updates
            for key, spread_data in cache.latest_spreads.items():
                updates.append({
                    'type': 'spread',
                    'key': key,
                    'data': spread_data
                })
            
            # Send triggered alerts
            from routers.alerts import triggered_alerts
            if triggered_alerts:
                updates.append({
                    'type': 'alerts',
                    'data': triggered_alerts[-5:]
                })
            
            if updates:
                data = json.dumps({
                    'timestamp': datetime.now().isoformat(),
                    'updates': updates
                }, default=str)
                yield f"data: {data}\n\n"
            else:
                yield f"data: {json.dumps({'heartbeat': True})}\n\n"
            
            await asyncio.sleep(0.5)  # 500ms update interval
            
        except asyncio.CancelledError:
            break
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
            await asyncio.sleep(1)


@router.get("/stream")
async def stream():
    """SSE endpoint for real-time updates."""
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )
