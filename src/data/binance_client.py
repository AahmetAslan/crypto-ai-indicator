"""
Binance Futures API Client
BTCUSDT Perpetual verileri çekmek için
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List
from datetime import datetime, timedelta
import requests
import time


class BinanceClient:
    """Binance Futures API istemcisi"""
    
    BASE_URL = "https://fapi.binance.com"
    
    def __init__(self, symbol: str = "BTCUSDT"):
        """
        Args:
            symbol: İşlem çifti (varsayılan: BTCUSDT)
        """
        self.symbol = symbol
        self.session = requests.Session()
    
    def get_klines(
        self, 
        interval: str = "1h", 
        limit: int = 500,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Mum (candlestick) verilerini çeker
        
        Args:
            interval: Zaman aralığı (1m, 5m, 15m, 1h, 4h, 1d)
            limit: Maksimum mum sayısı (max 1500)
            start_time: Başlangıç zamanı (ms)
            end_time: Bitiş zamanı (ms)
        
        Returns:
            OHLCV DataFrame
        """
        endpoint = f"{self.BASE_URL}/fapi/v1/klines"
        
        params = {
            "symbol": self.symbol,
            "interval": interval,
            "limit": limit
        }
        
        if start_time:
            params["startTime"] = start_time
        if end_time:
            params["endTime"] = end_time
        
        response = self.session.get(endpoint, params=params)
        response.raise_for_status()
        data = response.json()
        
        df = pd.DataFrame(data, columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "quote_volume", "trades", 
            "taker_buy_volume", "taker_buy_quote_volume", "ignore"
        ])
        
        # Veri tiplerini düzenle
        numeric_cols = ["open", "high", "low", "close", "volume", 
                       "quote_volume", "taker_buy_volume", "taker_buy_quote_volume"]
        df[numeric_cols] = df[numeric_cols].astype(float)
        
        # Zaman damgalarını çevir
        df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
        df["close_time"] = pd.to_datetime(df["close_time"], unit="ms")
        
        df.set_index("open_time", inplace=True)
        
        return df
    
    def get_order_book(self, limit: int = 100) -> Dict:
        """
        Emir defterini çeker
        
        Args:
            limit: Derinlik seviyesi (5, 10, 20, 50, 100, 500, 1000)
        
        Returns:
            Bid/Ask verileri
        """
        endpoint = f"{self.BASE_URL}/fapi/v1/depth"
        
        params = {
            "symbol": self.symbol,
            "limit": limit
        }
        
        response = self.session.get(endpoint, params=params)
        response.raise_for_status()
        data = response.json()
        
        return {
            "bids": [(float(price), float(qty)) for price, qty in data["bids"]],
            "asks": [(float(price), float(qty)) for price, qty in data["asks"]],
            "last_update_id": data["lastUpdateId"]
        }
    
    def get_ticker_24h(self) -> Dict:
        """24 saatlik ticker bilgisi"""
        endpoint = f"{self.BASE_URL}/fapi/v1/ticker/24hr"
        
        params = {"symbol": self.symbol}
        
        response = self.session.get(endpoint, params=params)
        response.raise_for_status()
        data = response.json()
        
        return {
            "price": float(data["lastPrice"]),
            "price_change": float(data["priceChange"]),
            "price_change_percent": float(data["priceChangePercent"]),
            "high_24h": float(data["highPrice"]),
            "low_24h": float(data["lowPrice"]),
            "volume_24h": float(data["volume"]),
            "quote_volume_24h": float(data["quoteVolume"]),
            "trades_24h": int(data["count"])
        }
    
    def get_funding_rate(self) -> Dict:
        """Fonlama oranını çeker"""
        endpoint = f"{self.BASE_URL}/fapi/v1/fundingRate"
        
        params = {
            "symbol": self.symbol,
            "limit": 1
        }
        
        response = self.session.get(endpoint, params=params)
        response.raise_for_status()
        data = response.json()
        
        if data:
            return {
                "funding_rate": float(data[0]["fundingRate"]),
                "funding_time": pd.to_datetime(data[0]["fundingTime"], unit="ms")
            }
        return {"funding_rate": 0, "funding_time": None}
    
    def get_open_interest(self) -> Dict:
        """Açık pozisyon miktarını çeker"""
        endpoint = f"{self.BASE_URL}/fapi/v1/openInterest"
        
        params = {"symbol": self.symbol}
        
        response = self.session.get(endpoint, params=params)
        response.raise_for_status()
        data = response.json()
        
        return {
            "open_interest": float(data["openInterest"]),
            "symbol": data["symbol"]
        }
    
    def get_long_short_ratio(self, period: str = "1h") -> Dict:
        """
        Long/Short pozisyon oranını çeker
        
        Args:
            period: Periyot (5m, 15m, 30m, 1h, 2h, 4h, 6h, 12h, 1d)
        """
        endpoint = f"{self.BASE_URL}/futures/data/globalLongShortAccountRatio"
        
        params = {
            "symbol": self.symbol,
            "period": period,
            "limit": 1
        }
        
        response = self.session.get(endpoint, params=params)
        response.raise_for_status()
        data = response.json()
        
        if data:
            return {
                "long_short_ratio": float(data[0]["longShortRatio"]),
                "long_account": float(data[0]["longAccount"]),
                "short_account": float(data[0]["shortAccount"]),
                "timestamp": pd.to_datetime(data[0]["timestamp"], unit="ms")
            }
        return {"long_short_ratio": 1, "long_account": 0.5, "short_account": 0.5}
    
    def get_historical_klines(
        self, 
        interval: str = "1h",
        days: int = 30
    ) -> pd.DataFrame:
        """
        Geçmiş mum verilerini çeker (birden fazla istek)
        
        Args:
            interval: Zaman aralığı
            days: Kaç günlük veri
        
        Returns:
            Birleştirilmiş OHLCV DataFrame
        """
        all_data = []
        end_time = int(datetime.now().timestamp() * 1000)
        start_time = int((datetime.now() - timedelta(days=days)).timestamp() * 1000)
        
        current_end = end_time
        
        while current_end > start_time:
            df = self.get_klines(
                interval=interval,
                limit=1500,
                end_time=current_end
            )
            
            if df.empty:
                break
            
            all_data.append(df)
            current_end = int(df.index[0].timestamp() * 1000) - 1
            
            # Rate limit
            time.sleep(0.1)
        
        if all_data:
            result = pd.concat(all_data)
            result = result[~result.index.duplicated(keep='first')]
            result.sort_index(inplace=True)
            return result
        
        return pd.DataFrame()


if __name__ == "__main__":
    # Test
    client = BinanceClient("BTCUSDT")
    
    print("=" * 50)
    print("BTCUSDT Perpetual - Canlı Veriler")
    print("=" * 50)
    
    # 24h ticker
    ticker = client.get_ticker_24h()
    print(f"\n📈 Fiyat: ${ticker['price']:,.2f}")
    print(f"📊 24h Değişim: {ticker['price_change_percent']:.2f}%")
    print(f"📦 24h Hacim: ${ticker['quote_volume_24h']:,.0f}")
    
    # Funding rate
    funding = client.get_funding_rate()
    print(f"\n💰 Funding Rate: {funding['funding_rate']*100:.4f}%")
    
    # Long/Short ratio
    ls_ratio = client.get_long_short_ratio()
    print(f"📊 Long/Short Ratio: {ls_ratio['long_short_ratio']:.2f}")
    
    # Open Interest
    oi = client.get_open_interest()
    print(f"📈 Open Interest: {oi['open_interest']:,.2f} BTC")
    
    # Son 10 mum
    print("\n📊 Son 10 Mum (1h):")
    klines = client.get_klines(interval="1h", limit=10)
    print(klines[["open", "high", "low", "close", "volume"]].tail())
