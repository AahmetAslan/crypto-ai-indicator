"""
Volume Analyzer
Hacim analizi modülü
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum


class VolumeSignal(Enum):
    """Hacim sinyalleri"""
    STRONG_BUY = "STRONG_BUY"
    BUY = "BUY"
    NEUTRAL = "NEUTRAL"
    SELL = "SELL"
    STRONG_SELL = "STRONG_SELL"


@dataclass
class VolumeMetrics:
    """Hacim metrikleri"""
    total_volume: float
    buy_volume: float
    sell_volume: float
    buy_sell_ratio: float
    volume_sma: float
    volume_spike: bool
    relative_volume: float  # Ortalamaya göre hacim


class VolumeAnalyzer:
    """Hacim analiz sınıfı"""
    
    def __init__(self, sma_period: int = 20, spike_threshold: float = 2.0):
        """
        Args:
            sma_period: Hacim SMA periyodu
            spike_threshold: Hacim spike eşiği (ortalama katı)
        """
        self.sma_period = sma_period
        self.spike_threshold = spike_threshold
        self.volume_history: List[float] = []
        self.buy_volume_history: List[float] = []
        self.sell_volume_history: List[float] = []
    
    def analyze(self, df: pd.DataFrame) -> VolumeMetrics:
        """
        DataFrame'den hacim analizi yapar
        
        Args:
            df: OHLCV DataFrame (Binance'den gelen)
        
        Returns:
            VolumeMetrics
        """
        if df.empty:
            return VolumeMetrics(0, 0, 0, 1, 0, False, 0)
        
        # Son satır için analiz
        latest = df.iloc[-1]
        
        total_volume = latest["volume"]
        buy_volume = latest.get("taker_buy_volume", total_volume / 2)
        sell_volume = total_volume - buy_volume
        
        # Buy/Sell ratio
        buy_sell_ratio = buy_volume / sell_volume if sell_volume > 0 else 1
        
        # Volume SMA
        if len(df) >= self.sma_period:
            volume_sma = df["volume"].tail(self.sma_period).mean()
        else:
            volume_sma = df["volume"].mean()
        
        # Relative volume (ortalamaya göre)
        relative_volume = total_volume / volume_sma if volume_sma > 0 else 1
        
        # Volume spike tespiti
        volume_spike = relative_volume >= self.spike_threshold
        
        # Geçmişi güncelle
        self.volume_history.append(total_volume)
        self.buy_volume_history.append(buy_volume)
        self.sell_volume_history.append(sell_volume)
        
        # Geçmişi sınırla
        max_history = 1000
        if len(self.volume_history) > max_history:
            self.volume_history = self.volume_history[-max_history:]
            self.buy_volume_history = self.buy_volume_history[-max_history:]
            self.sell_volume_history = self.sell_volume_history[-max_history:]
        
        return VolumeMetrics(
            total_volume=total_volume,
            buy_volume=buy_volume,
            sell_volume=sell_volume,
            buy_sell_ratio=buy_sell_ratio,
            volume_sma=volume_sma,
            volume_spike=volume_spike,
            relative_volume=relative_volume
        )
    
    def get_volume_profile(self, df: pd.DataFrame, bins: int = 20) -> Dict:
        """
        Fiyat seviyelerine göre hacim profili oluşturur
        
        Args:
            df: OHLCV DataFrame
            bins: Fiyat aralığı sayısı
        
        Returns:
            Volume profile verileri
        """
        if df.empty or len(df) < 2:
            return {"levels": [], "poc": 0, "value_area_high": 0, "value_area_low": 0}
        
        # Tipik fiyat hesapla
        df = df.copy()
        df["typical_price"] = (df["high"] + df["low"] + df["close"]) / 3
        
        # Fiyat aralıklarını oluştur
        price_min = df["low"].min()
        price_max = df["high"].max()
        price_bins = np.linspace(price_min, price_max, bins + 1)
        
        # Her aralık için hacim topla
        volume_at_price = []
        for i in range(len(price_bins) - 1):
            low = price_bins[i]
            high = price_bins[i + 1]
            mid = (low + high) / 2
            
            # Bu aralıktaki mumların hacmini topla
            mask = (df["typical_price"] >= low) & (df["typical_price"] < high)
            vol = df.loc[mask, "volume"].sum()
            
            volume_at_price.append({
                "price_low": low,
                "price_high": high,
                "price_mid": mid,
                "volume": vol
            })
        
        # POC (Point of Control) - En yüksek hacimli seviye
        if volume_at_price:
            poc_level = max(volume_at_price, key=lambda x: x["volume"])
            poc = poc_level["price_mid"]
            
            # Value Area (hacmin %70'ini içeren bölge)
            total_vol = sum(x["volume"] for x in volume_at_price)
            target_vol = total_vol * 0.7
            
            # POC'dan başlayarak genişle
            sorted_by_vol = sorted(volume_at_price, key=lambda x: x["volume"], reverse=True)
            cumulative_vol = 0
            value_area_prices = []
            
            for level in sorted_by_vol:
                cumulative_vol += level["volume"]
                value_area_prices.append(level["price_mid"])
                if cumulative_vol >= target_vol:
                    break
            
            value_area_high = max(value_area_prices) if value_area_prices else price_max
            value_area_low = min(value_area_prices) if value_area_prices else price_min
        else:
            poc = 0
            value_area_high = 0
            value_area_low = 0
        
        return {
            "levels": volume_at_price,
            "poc": poc,
            "value_area_high": value_area_high,
            "value_area_low": value_area_low
        }
    
    def get_signal(self, df: pd.DataFrame) -> VolumeSignal:
        """
        Hacim bazlı trading sinyali üretir
        
        Returns:
            VolumeSignal
        """
        if df.empty or len(df) < 5:
            return VolumeSignal.NEUTRAL
        
        metrics = self.analyze(df)
        
        # Sinyal mantığı:
        # 1. Hacim spike + yüksek buy ratio = STRONG_BUY
        # 2. Hacim spike + düşük buy ratio = STRONG_SELL
        # 3. Normal hacim + buy baskısı = BUY
        # 4. Normal hacim + sell baskısı = SELL
        
        if metrics.volume_spike:
            if metrics.buy_sell_ratio > 1.5:
                return VolumeSignal.STRONG_BUY
            elif metrics.buy_sell_ratio < 0.67:
                return VolumeSignal.STRONG_SELL
        
        if metrics.buy_sell_ratio > 1.2:
            return VolumeSignal.BUY
        elif metrics.buy_sell_ratio < 0.83:
            return VolumeSignal.SELL
        
        return VolumeSignal.NEUTRAL
    
    def get_cvd(self, df: pd.DataFrame) -> pd.Series:
        """
        Cumulative Volume Delta (CVD) hesaplar
        
        Alış hacmi - Satış hacmi toplamı
        Trend yönünü gösterir
        
        Returns:
            CVD Series
        """
        if df.empty:
            return pd.Series()
        
        df = df.copy()
        
        if "taker_buy_volume" in df.columns:
            df["buy_volume"] = df["taker_buy_volume"]
            df["sell_volume"] = df["volume"] - df["taker_buy_volume"]
        else:
            # Tahmin: Yeşil mum = buy dominant, Kırmızı mum = sell dominant
            df["is_green"] = df["close"] > df["open"]
            df["buy_volume"] = np.where(df["is_green"], df["volume"] * 0.6, df["volume"] * 0.4)
            df["sell_volume"] = df["volume"] - df["buy_volume"]
        
        df["delta"] = df["buy_volume"] - df["sell_volume"]
        df["cvd"] = df["delta"].cumsum()
        
        return df["cvd"]
    
    def get_summary(self, df: pd.DataFrame) -> str:
        """Hacim analizi özeti"""
        if df.empty:
            return "Veri yok"
        
        metrics = self.analyze(df)
        signal = self.get_signal(df)
        profile = self.get_volume_profile(df)
        
        spike_indicator = "🔥 SPIKE!" if metrics.volume_spike else ""
        
        summary = f"""
📊 Hacim Analizi
━━━━━━━━━━━━━━━━━━━━━
📦 Toplam Hacim: {metrics.total_volume:,.2f} BTC {spike_indicator}
🟢 Alış Hacmi: {metrics.buy_volume:,.2f} BTC
🔴 Satış Hacmi: {metrics.sell_volume:,.2f} BTC
📈 Buy/Sell Ratio: {metrics.buy_sell_ratio:.2f}

📊 Ortalama Karşılaştırma:
   Hacim SMA({self.sma_period}): {metrics.volume_sma:,.2f} BTC
   Relative Volume: {metrics.relative_volume:.2f}x

📍 Volume Profile:
   POC: ${profile['poc']:,.2f}
   Value Area High: ${profile['value_area_high']:,.2f}
   Value Area Low: ${profile['value_area_low']:,.2f}

🎯 Sinyal: {signal.value}
"""
        return summary


if __name__ == "__main__":
    # Test için örnek veri oluştur
    np.random.seed(42)
    dates = pd.date_range(start="2024-01-01", periods=100, freq="1H")
    
    df = pd.DataFrame({
        "open": 94000 + np.cumsum(np.random.randn(100) * 50),
        "high": 0,
        "low": 0,
        "close": 0,
        "volume": np.random.uniform(100, 500, 100),
        "taker_buy_volume": 0
    })
    
    df["high"] = df["open"] + np.random.uniform(50, 200, 100)
    df["low"] = df["open"] - np.random.uniform(50, 200, 100)
    df["close"] = df["open"] + np.random.randn(100) * 100
    df["taker_buy_volume"] = df["volume"] * np.random.uniform(0.4, 0.6, 100)
    df.index = dates
    
    analyzer = VolumeAnalyzer(sma_period=20, spike_threshold=2.0)
    print(analyzer.get_summary(df))
    
    # CVD hesapla
    cvd = analyzer.get_cvd(df)
    print(f"\n📈 Son CVD değeri: {cvd.iloc[-1]:,.2f}")
