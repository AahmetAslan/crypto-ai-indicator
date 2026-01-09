"""
CoinGecko API Client
Ücretsiz, API key gerektirmez, her yerden erişilebilir
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List
from datetime import datetime, timedelta
import requests
import time


class CoinGeckoClient:
    """CoinGecko API istemcisi - Ücretsiz ve her yerden erişilebilir"""
    
    BASE_URL = "https://api.coingecko.com/api/v3"
    
    def __init__(self, coin_id: str = "bitcoin"):
        """
        Args:
            coin_id: Coin ID (bitcoin, ethereum, etc.)
        """
        self.coin_id = coin_id
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "CryptoAI/1.0",
            "Accept": "application/json"
        })
    
    def get_price(self, vs_currency: str = "usd") -> Dict:
        """
        Anlık fiyat bilgisi
        
        Args:
            vs_currency: Para birimi (usd, try, eur, etc.)
        
        Returns:
            Fiyat bilgileri
        """
        endpoint = f"{self.BASE_URL}/simple/price"
        
        params = {
            "ids": self.coin_id,
            "vs_currencies": vs_currency,
            "include_24hr_change": "true",
            "include_24hr_vol": "true",
            "include_market_cap": "true"
        }
        
        response = self.session.get(endpoint, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        coin_data = data.get(self.coin_id, {})
        
        return {
            "price": coin_data.get(vs_currency, 0),
            "price_change_24h": coin_data.get(f"{vs_currency}_24h_change", 0),
            "volume_24h": coin_data.get(f"{vs_currency}_24h_vol", 0),
            "market_cap": coin_data.get(f"{vs_currency}_market_cap", 0)
        }
    
    def get_market_data(self) -> Dict:
        """Detaylı market verileri"""
        endpoint = f"{self.BASE_URL}/coins/{self.coin_id}"
        
        params = {
            "localization": "false",
            "tickers": "false",
            "community_data": "false",
            "developer_data": "false"
        }
        
        response = self.session.get(endpoint, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        market = data.get("market_data", {})
        
        return {
            "price": market.get("current_price", {}).get("usd", 0),
            "ath": market.get("ath", {}).get("usd", 0),
            "ath_change_percentage": market.get("ath_change_percentage", {}).get("usd", 0),
            "high_24h": market.get("high_24h", {}).get("usd", 0),
            "low_24h": market.get("low_24h", {}).get("usd", 0),
            "price_change_24h": market.get("price_change_percentage_24h", 0),
            "price_change_7d": market.get("price_change_percentage_7d", 0),
            "price_change_30d": market.get("price_change_percentage_30d", 0),
            "circulating_supply": market.get("circulating_supply", 0),
            "total_supply": market.get("total_supply", 0),
            "market_cap": market.get("market_cap", {}).get("usd", 0),
            "total_volume": market.get("total_volume", {}).get("usd", 0)
        }
    
    def get_ohlc(self, days: int = 7, vs_currency: str = "usd") -> pd.DataFrame:
        """
        OHLC verileri (mum grafik için)
        
        Args:
            days: Kaç günlük veri (1, 7, 14, 30, 90, 180, 365)
            vs_currency: Para birimi
        
        Returns:
            OHLC DataFrame
        """
        endpoint = f"{self.BASE_URL}/coins/{self.coin_id}/ohlc"
        
        params = {
            "vs_currency": vs_currency,
            "days": days
        }
        
        response = self.session.get(endpoint, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        # Format: [[timestamp, open, high, low, close], ...]
        df = pd.DataFrame(data, columns=["timestamp", "open", "high", "low", "close"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)
        
        return df
    
    def get_market_chart(self, days: int = 30, vs_currency: str = "usd") -> pd.DataFrame:
        """
        Fiyat, hacim ve market cap geçmişi
        
        Args:
            days: Kaç günlük veri
            vs_currency: Para birimi
        
        Returns:
            DataFrame with price, volume, market_cap
        """
        endpoint = f"{self.BASE_URL}/coins/{self.coin_id}/market_chart"
        
        params = {
            "vs_currency": vs_currency,
            "days": days
        }
        
        response = self.session.get(endpoint, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        prices = pd.DataFrame(data["prices"], columns=["timestamp", "price"])
        volumes = pd.DataFrame(data["total_volumes"], columns=["timestamp", "volume"])
        market_caps = pd.DataFrame(data["market_caps"], columns=["timestamp", "market_cap"])
        
        # Merge all
        df = prices.merge(volumes, on="timestamp").merge(market_caps, on="timestamp")
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)
        
        return df
    
    def get_global_data(self) -> Dict:
        """Global kripto market verileri"""
        endpoint = f"{self.BASE_URL}/global"
        
        response = self.session.get(endpoint, timeout=15)
        response.raise_for_status()
        data = response.json()["data"]
        
        return {
            "total_market_cap": data.get("total_market_cap", {}).get("usd", 0),
            "total_volume": data.get("total_volume", {}).get("usd", 0),
            "btc_dominance": data.get("market_cap_percentage", {}).get("btc", 0),
            "eth_dominance": data.get("market_cap_percentage", {}).get("eth", 0),
            "active_cryptocurrencies": data.get("active_cryptocurrencies", 0),
            "markets": data.get("markets", 0)
        }
    
    def get_trending(self) -> List[Dict]:
        """Trend olan coinler"""
        endpoint = f"{self.BASE_URL}/search/trending"
        
        response = self.session.get(endpoint, timeout=15)
        response.raise_for_status()
        data = response.json()
        
        trending = []
        for coin in data.get("coins", [])[:10]:
            item = coin.get("item", {})
            trending.append({
                "name": item.get("name"),
                "symbol": item.get("symbol"),
                "market_cap_rank": item.get("market_cap_rank"),
                "price_btc": item.get("price_btc", 0)
            })
        
        return trending


if __name__ == "__main__":
    # Test
    client = CoinGeckoClient("bitcoin")
    
    print("=" * 50)
    print("BITCOIN - COINGECKO CANLI VERİLER")
    print("=" * 50)
    
    try:
        # Fiyat
        price = client.get_price("usd")
        print(f"\n💰 Fiyat: ${price['price']:,.2f}")
        print(f"📊 24h Değişim: {price['price_change_24h']:+.2f}%")
        print(f"📦 24h Hacim: ${price['volume_24h']:,.0f}")
        print(f"📈 Market Cap: ${price['market_cap']:,.0f}")
        
        # Market Data
        print("\n--- DETAYLI VERİLER ---")
        market = client.get_market_data()
        print(f"📈 ATH: ${market['ath']:,.2f} ({market['ath_change_percentage']:+.1f}%)")
        print(f"📊 24h High: ${market['high_24h']:,.2f}")
        print(f"📉 24h Low: ${market['low_24h']:,.2f}")
        print(f"📅 7d Değişim: {market['price_change_7d']:+.2f}%")
        print(f"📅 30d Değişim: {market['price_change_30d']:+.2f}%")
        
        # OHLC
        print("\n--- SON 5 MUM (7 gün) ---")
        ohlc = client.get_ohlc(days=7)
        print(ohlc.tail())
        
        # Global
        print("\n--- GLOBAL PİYASA ---")
        global_data = client.get_global_data()
        print(f"🌍 Toplam Market Cap: ${global_data['total_market_cap']/1e12:.2f}T")
        print(f"📊 BTC Dominance: {global_data['btc_dominance']:.1f}%")
        print(f"📊 ETH Dominance: {global_data['eth_dominance']:.1f}%")
        
        # Trending
        print("\n--- TREND COINLER ---")
        trending = client.get_trending()
        for i, coin in enumerate(trending[:5], 1):
            print(f"{i}. {coin['symbol']} - {coin['name']} (Rank: {coin['market_cap_rank']})")
        
        print("\n✅ CoinGecko API bağlantısı başarılı!")
        
    except Exception as e:
        print(f"\n❌ Hata: {e}")
