"""Alert management endpoints."""

from fastapi import APIRouter, HTTPException
from typing import List
from datetime import datetime

from database import db
from models import Alert, AlertCreate
from cache import cache

router = APIRouter(prefix="/api/alerts", tags=["alerts"])

# In-memory triggered alerts for SSE
triggered_alerts: List[dict] = []


@router.get("")
async def get_alerts():
    """Get all active alerts."""
    alerts = []
    if db.pool:
        alerts = await db.get_alerts(active_only=True)
    return {"alerts": alerts, "triggered": triggered_alerts[-20:]}


@router.post("")
async def create_alert(alert: AlertCreate):
    """Create a new alert."""
    if not db.pool:
        return {"error": "Database not connected", "message": "Cannot create alert"}
    alert_dict = alert.model_dump()
    alert_id = await db.create_alert(alert_dict)
    return {"id": alert_id, "message": "Alert created", **alert_dict}


@router.delete("/{alert_id}")
async def delete_alert(alert_id: int):
    """Delete an alert."""
    if not db.pool:
        return {"error": "Database not connected"}
    await db.delete_alert(alert_id)
    return {"message": f"Alert {alert_id} deleted"}


async def check_alerts():
    """Check all alerts against current values. Called periodically."""
    if not db.pool:
        return  # Skip if database not connected
    alerts = await db.get_alerts(active_only=True)
    
    for alert in alerts:
        try:
            value = await _get_alert_value(alert)
            if value is None:
                continue
            
            triggered = _check_condition(alert, value)
            
            if triggered and not alert['triggered']:
                if db.pool:
                    await db.update_alert_triggered(alert['id'], True)
                triggered_alerts.append({
                    'alert_id': alert['id'],
                    'metric': alert['metric'],
                    'value': value,
                    'threshold': alert['threshold'],
                    'triggered_at': datetime.now().isoformat()
                })
                if len(triggered_alerts) > 100:
                    triggered_alerts.pop(0)
        except Exception:
            pass


async def _get_alert_value(alert: dict) -> float:
    """Get current value for alert metric."""
    metric = alert['metric']
    
    if metric == 'price' and alert.get('symbol'):
        return cache.get_last_price(alert['symbol'])
    
    if metric == 'z_score' and alert.get('symbol1') and alert.get('symbol2'):
        spread_data = cache.get_spread(alert['symbol1'], alert['symbol2'])
        return spread_data.get('z_score') if spread_data else None
    
    if metric == 'spread' and alert.get('symbol1') and alert.get('symbol2'):
        spread_data = cache.get_spread(alert['symbol1'], alert['symbol2'])
        return spread_data.get('spread') if spread_data else None
    
    return None


def _check_condition(alert: dict, value: float) -> bool:
    """Check if alert condition is met."""
    threshold = alert['threshold']
    condition = alert['condition']
    
    if condition == '>':
        return value > threshold
    elif condition == '<':
        return value < threshold
    elif condition == '==':
        return abs(value - threshold) < 0.0001
    
    # Crossing conditions need previous value
    key = f"{alert['metric']}_{alert.get('symbol', '')}_{alert.get('symbol1', '')}_{alert.get('symbol2', '')}"
    prev = cache.previous_values.get(key)
    cache.previous_values[key] = value
    
    if prev is None:
        return False
    
    if condition == 'crosses_above':
        return prev < threshold <= value
    elif condition == 'crosses_below':
        return prev > threshold >= value
    
    return False
