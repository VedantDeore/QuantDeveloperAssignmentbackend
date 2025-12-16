# Quant Analytics Backend

Real-time trading analytics API built with FastAPI.

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```

Server runs at `http://localhost:8000`

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /` | Health check |
| `GET /api/ticks/{symbol}` | Get tick data |
| `GET /api/ohlc/{symbol}` | Get OHLC candles |
| `GET /api/analytics/spread` | Spread & Z-score |
| `GET /api/analytics/regression` | Hedge ratio |
| `GET /api/analytics/adf` | ADF stationarity test |
| `GET /api/alerts` | Get alerts |
| `POST /api/alerts` | Create alert |
| `GET /api/stream` | SSE live updates |

## Environment Variables

```
DATABASE_URL=postgresql://...  # Supabase pooler URL
```

## Deploy to Render

1. Create Web Service → Connect GitHub
2. Build: `pip install -r requirements.txt`
3. Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`
4. Add `DATABASE_URL` env var

## Tech Stack

- FastAPI + Uvicorn
- asyncpg (PostgreSQL)
- NumPy, Pandas, Statsmodels
- Binance WebSocket
