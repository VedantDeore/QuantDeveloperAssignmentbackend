"""
Binance WebSocket data ingestion.
Connects to Binance Futures streams and ingests tick data.
"""

import asyncio
import websockets
import json
from datetime import datetime
from typing import List, Callable, Optional, Set
import logging
from cache import cache

logger = logging.getLogger(__name__)


class BinanceIngestion:
    """WebSocket client for Binance Futures tick data"""
    
    BINANCE_WS_BASE = "wss://fstream.binance.com/ws"
    
    def __init__(self, symbols: List[str] = None):
        self.symbols: Set[str] = set(s.lower() for s in (symbols or ["btcusdt", "ethusdt"]))
        self.websockets: dict = {}
        self.running = False
        self.on_tick_callbacks: List[Callable] = []
        self.reconnect_delay = 1
        self.max_reconnect_delay = 60
        
    def add_symbol(self, symbol: str):
        """Add a symbol to track"""
        self.symbols.add(symbol.lower())
        if self.running:
            asyncio.create_task(self._connect_symbol(symbol.lower()))
    
    def remove_symbol(self, symbol: str):
        """Remove a symbol from tracking"""
        symbol = symbol.lower()
        self.symbols.discard(symbol)
        if symbol in self.websockets:
            asyncio.create_task(self._disconnect_symbol(symbol))
    
    def on_tick(self, callback: Callable):
        """Register callback for tick events"""
        self.on_tick_callbacks.append(callback)
    
    async def start(self):
        """Start ingesting data from all symbols"""
        if self.running:
            return
        
        self.running = True
        logger.info(f"Starting Binance ingestion for symbols: {self.symbols}")
        
        # Connect to all symbols
        tasks = [self._connect_symbol(symbol) for symbol in self.symbols]
        await asyncio.gather(*tasks, return_exceptions=True)
    
    async def stop(self):
        """Stop all connections"""
        self.running = False
        for symbol in list(self.websockets.keys()):
            await self._disconnect_symbol(symbol)
        logger.info("Binance ingestion stopped")
    
    async def _connect_symbol(self, symbol: str):
        """Connect to a single symbol's WebSocket"""
        url = f"{self.BINANCE_WS_BASE}/{symbol}@trade"
        
        while self.running and symbol in self.symbols:
            try:
                async with websockets.connect(url) as ws:
                    self.websockets[symbol] = ws
                    logger.info(f"Connected to Binance stream: {symbol}")
                    self.reconnect_delay = 1  # Reset delay on successful connect
                    
                    async for message in ws:
                        if not self.running:
                            break
                        await self._process_message(message, symbol)
                        
            except websockets.exceptions.ConnectionClosed as e:
                logger.warning(f"Connection closed for {symbol}: {e}")
            except Exception as e:
                logger.error(f"Error in {symbol} stream: {e}")
            
            if self.running and symbol in self.symbols:
                logger.info(f"Reconnecting to {symbol} in {self.reconnect_delay}s...")
                await asyncio.sleep(self.reconnect_delay)
                self.reconnect_delay = min(self.reconnect_delay * 2, self.max_reconnect_delay)
    
    async def _disconnect_symbol(self, symbol: str):
        """Disconnect from a symbol's WebSocket"""
        if symbol in self.websockets:
            try:
                await self.websockets[symbol].close()
            except:
                pass
            del self.websockets[symbol]
            logger.info(f"Disconnected from {symbol}")
    
    async def _process_message(self, message: str, symbol: str):
        """Process incoming WebSocket message"""
        try:
            data = json.loads(message)
            
            if data.get('e') != 'trade':
                return
            
            # Normalize tick data
            tick = {
                'symbol': symbol,
                'timestamp': datetime.fromtimestamp(data['T'] / 1000),
                'price': float(data['p']),
                'size': float(data['q'])
            }
            
            # Add to cache
            cache.add_tick(symbol, tick)
            
            # Notify callbacks
            for callback in self.on_tick_callbacks:
                try:
                    if asyncio.iscoroutinefunction(callback):
                        await callback(tick)
                    else:
                        callback(tick)
                except Exception as e:
                    logger.error(f"Error in tick callback: {e}")
                    
        except json.JSONDecodeError:
            logger.warning(f"Invalid JSON from {symbol}")
        except Exception as e:
            logger.error(f"Error processing message from {symbol}: {e}")
    
    def get_connection_status(self) -> dict:
        """Get status of all connections"""
        return {
            'running': self.running,
            'symbols': list(self.symbols),
            'connected': list(self.websockets.keys()),
            'tick_counts': {s: cache.get_tick_count(s) for s in self.symbols}
        }


# Global ingestion instance
ingestion = BinanceIngestion()
