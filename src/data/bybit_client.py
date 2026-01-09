"""
Bybit API Client
Türkiye'den erişilebilir - Binance alternatifi
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List
from datetime import datetime, timedelta
import requests
import time


class BybitClient:
    """Bybit API istemcisi - Türkiye'den erişilebilir"""
    
    BASE_URL = "https://api.bybit.com"
    
    def __init__(self, symbol: str = "BTCUSDT"):
        """
        Args:
            symbol: İşlem çifti (varsayılan: BTCUSDT)
        """
        self.symbol = symbol
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "CryptoAI/1.0"
        })
    
    def get_klines(
        self, 
        interval: str = "60",  # Dakika cinsinden: 1, 3, 5, 15, 30, 60, 120, 240, 360, 720, D, W, M
        limit: int = 200,
        category: str = "linear"  # linear = USDT perpetual
    ) -> pd.DataFrame:
        """
        Mum (candlestick) verilerini çeker
        
        Args:
            interval: Zaman aralığı (dakika veya D/W/M)
            limit: Maksimum mum sayısı (max 1000)
            category: linear (USDT), inverse
        
        Returns:
            OHLCV DataFrame
        """
        endpoint = f"{self.BASE_URL}/v5/market/kline"
        
        params = {
            "category": category,
            "symbol": self.symbol,
            "interval": interval,
            "limit": limit
        }
        
        response = self.session.get(endpoint, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data["retCode"] != 0:
            raise Exception(f"Bybit API error: {data['retMsg']}")
        
        # Bybit format: [startTime, openPrice, highPrice, lowPrice, closePrice, volume, turnover]
        rows = data["result"]["list"]
        
        df = pd.DataFrame(rows, columns=[
            "open_time", "open", "high", "low", "close", "volume", "turnover"
        ])
        
        # Veri tiplerini düzenle
        numeric_cols = ["open", "high", "low", "close", "volume", "turnover"]
        df[numeric_cols] = df[numeric_cols].astype(float)
        
        # Zaman damgasını çevir
        df["open_time"] = pd.to_datetime(df["open_time"].astype(int), unit="ms")
        df.set_index("open_time", inplace=True)
        
        # Bybit verileri ters sırada geliyor, düzelt
        df = df.sort_index()
        
        return df
    
    def get_ticker(self, category: str = "linear") -> Dict:
        """24 saatlik ticker bilgisi"""
        endpoint = f"{self.BASE_URL}/v5/market/tickers"
        
        params = {
            "category": category,
            "symbol": self.symbol
        }
        
        response = self.session.get(endpoint, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data["retCode"] != 0:
            raise Exception(f"Bybit API error: {data['retMsg']}")
        
        ticker = data["result"]["list"][0]
        
        return {
            "symbol": ticker["symbol"],
            "price": float(ticker["lastPrice"]),
            "price_24h_pcnt": float(ticker["price24hPcnt"]) * 100,
            "high_24h": float(ticker["highPrice24h"]),
            "low_24h": float(ticker["lowPrice24h"]),
            "volume_24h": float(ticker["volume24h"]),
            "turnover_24h": float(ticker["turnover24h"]),
            "bid": float(ticker["bid1Price"]),
            "ask": float(ticker["ask1Price"]),
            "open_interest": float(ticker.get("openInterest", 0)),
            "funding_rate": float(ticker.get("fundingRate", 0))
        }
    
    def get_order_book(self, limit: int = 50, category: str = "linear") -> Dict:
        """
        Emir defterini çeker
        
        Args:
            limit: Derinlik seviyesi (1-500)
        
        Returns:
            Bid/Ask verileri
        """
        endpoint = f"{self.BASE_URL}/v5/market/orderbook"
        
        params = {
            "category": category,
            "symbol": self.symbol,
            "limit": limit
        }
        
        response = self.session.get(endpoint, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data["retCode"] != 0:
            raise Exception(f"Bybit API error: {data['retMsg']}")
        
        result = data["result"]
        
        return {
            "bids": [(float(price), float(qty)) for price, qty in result["b"]],
            "asks": [(float(price), float(qty)) for price, qty in result["a"]],
            "ts": result["ts"]
        }
    
    def get_funding_rate(self, category: str = "linear") -> Dict:
        """Fonlama oranını çeker"""
        endpoint = f"{self.BASE_URL}/v5/market/funding/history"
        
        params = {
            "category": category,
            "symbol": self.symbol,
            "limit": 1
        }
        
        response = self.session.get(endpoint, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data["retCode"] != 0 or not data["result"]["list"]:
            return {"funding_rate": 0, "funding_time": None}
        
        funding = data["result"]["list"][0]
        
        return {
            "funding_rate": float(funding["fundingRate"]),
            "funding_time": pd.to_datetime(int(funding["fundingRateTimestamp"]), unit="ms")
        }
    
    def get_open_interest(self, category: str = "linear") -> Dict:
        """Açık pozisyon miktarını çeker"""
        endpoint = f"{self.BASE_URL}/v5/market/open-interest"
        
        params = {
            "category": category,
            "symbol": self.symbol,
            "intervalTime": "1h",
            "limit": 1
        }
        
        response = self.session.get(endpoint, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data["retCode"] != 0 or not data["result"]["list"]:
            return {"open_interest": 0}
        
        oi = data["result"]["list"][0]
        
        return {
            "open_interest": float(oi["openInterest"]),
            "timestamp": pd.to_datetime(int(oi["timestamp"]), unit="ms")
        }
    
    def get_long_short_ratio(self, period: str = "1h") -> Dict:
        """
        Long/Short pozisyon oranını çeker
        
        Args:
            period: 5min, 15min, 30min, 1h, 4h, 1d
        """
        endpoint = f"{self.BASE_URL}/v5/market/account-ratio"
        
        params = {
            "category": "linear",
            "symbol": self.symbol,
            "period": period,
            "limit": 1
        }
        
        response = self.session.get(endpoint, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()
        
        if data["retCode"] != 0 or not data["result"]["list"]:
            return {"buy_ratio": 0.5, "sell_ratio": 0.5}
        
        ratio = data["result"]["list"][0]
        
        return {
            "buy_ratio": float(ratio["buyRatio"]),
            "sell_ratio": float(ratio["sellRatio"]),
            "timestamp": pd.to_datetime(int(ratio["timestamp"]), unit="ms")
        }


if __name__ == "__main__":
    # Test
    client = BybitClient("BTCUSDT")
    
    print("=" * 50)
    print("BTCUSDT - BYBIT CANLI VERİLER")
    print("=" * 50)
    
    try:
        # Ticker
        ticker = client.get_ticker()
        print(f"\n💰 Fiyat: ${ticker['price']:,.2f}")
        print(f"📊 24h Değişim: {ticker['price_24h_pcnt']:+.2f}%")
        print(f"📦 24h Hacim: {ticker['volume_24h']:,.2f} BTC")
        print(f"💵 Turnover: ${ticker['turnover_24h']:,.0f}")
        
        # Funding
        funding = client.get_funding_rate()
        print(f"\n💰 Funding Rate: {funding['funding_rate']*100:.4f}%")
        
        # Long/Short
        ls = client.get_long_short_ratio()
        print(f"📈 Long: {ls['buy_ratio']*100:.1f}% | Short: {ls['sell_ratio']*100:.1f}%")
        
        # Open Interest
        oi = client.get_open_interest()
        print(f"📊 Open Interest: {oi['open_interest']:,.2f} BTC")
        
        # Klines
        print("\n📊 Son 5 Mum (1h):")
        klines = client.get_klines(interval="60", limit=5)
        print(klines[["open", "high", "low", "close", "volume"]])
        
        print("\n✅ Bybit API bağlantısı başarılı!")
        
    except Exception as e:
        print(f"\n❌ Hata: {e}")
