"""
Order Book Analyzer
Emir defteri derinlik analizi
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass


@dataclass
class OrderBookMetrics:
    """Emir defteri metrikleri"""
    bid_volume: float  # Toplam alış hacmi
    ask_volume: float  # Toplam satış hacmi
    imbalance: float   # -1 ile 1 arası (pozitif = alış baskısı)
    spread: float      # Fiyat farkı (%)
    best_bid: float    # En iyi alış fiyatı
    best_ask: float    # En iyi satış fiyatı
    mid_price: float   # Orta fiyat
    whale_walls: List[Dict]  # Büyük emirler


class OrderBookAnalyzer:
    """Emir defteri analiz sınıfı"""
    
    def __init__(self, whale_threshold: float = 10.0):
        """
        Args:
            whale_threshold: Whale wall eşiği (BTC cinsinden)
        """
        self.whale_threshold = whale_threshold
        self.history: List[OrderBookMetrics] = []
    
    def analyze(self, order_book: Dict) -> OrderBookMetrics:
        """
        Emir defterini analiz eder
        
        Args:
            order_book: Binance'den gelen order book verisi
        
        Returns:
            OrderBookMetrics
        """
        bids = order_book["bids"]  # [(price, qty), ...]
        asks = order_book["asks"]  # [(price, qty), ...]
        
        # Toplam hacimler
        bid_volume = sum(qty for _, qty in bids)
        ask_volume = sum(qty for _, qty in asks)
        
        # Imbalance hesaplama (-1 ile 1 arası)
        total_volume = bid_volume + ask_volume
        imbalance = (bid_volume - ask_volume) / total_volume if total_volume > 0 else 0
        
        # Spread hesaplama
        best_bid = bids[0][0] if bids else 0
        best_ask = asks[0][0] if asks else 0
        mid_price = (best_bid + best_ask) / 2 if best_bid and best_ask else 0
        spread = ((best_ask - best_bid) / mid_price * 100) if mid_price > 0 else 0
        
        # Whale wall tespiti
        whale_walls = self._detect_whale_walls(bids, asks)
        
        metrics = OrderBookMetrics(
            bid_volume=bid_volume,
            ask_volume=ask_volume,
            imbalance=imbalance,
            spread=spread,
            best_bid=best_bid,
            best_ask=best_ask,
            mid_price=mid_price,
            whale_walls=whale_walls
        )
        
        self.history.append(metrics)
        
        # Geçmiş verileri sınırla (son 1000)
        if len(self.history) > 1000:
            self.history = self.history[-1000:]
        
        return metrics
    
    def _detect_whale_walls(
        self, 
        bids: List[Tuple[float, float]], 
        asks: List[Tuple[float, float]]
    ) -> List[Dict]:
        """
        Büyük emir duvarlarını tespit eder
        
        Returns:
            Whale wall listesi
        """
        walls = []
        
        # Büyük alış emirleri
        for price, qty in bids:
            if qty >= self.whale_threshold:
                walls.append({
                    "side": "BID",
                    "price": price,
                    "quantity": qty,
                    "value_usd": price * qty
                })
        
        # Büyük satış emirleri
        for price, qty in asks:
            if qty >= self.whale_threshold:
                walls.append({
                    "side": "ASK",
                    "price": price,
                    "quantity": qty,
                    "value_usd": price * qty
                })
        
        # Değere göre sırala
        walls.sort(key=lambda x: x["value_usd"], reverse=True)
        
        return walls[:10]  # En büyük 10 duvar
    
    def get_pressure(self, depth_levels: int = 10) -> str:
        """
        Belirli seviyedeki alış/satış baskısını analiz eder
        
        Returns:
            "BUY_PRESSURE", "SELL_PRESSURE", veya "NEUTRAL"
        """
        if not self.history:
            return "NEUTRAL"
        
        latest = self.history[-1]
        
        if latest.imbalance > 0.2:
            return "BUY_PRESSURE"
        elif latest.imbalance < -0.2:
            return "SELL_PRESSURE"
        else:
            return "NEUTRAL"
    
    def get_imbalance_signal(self) -> Dict:
        """
        Imbalance bazlı sinyal üretir
        
        Returns:
            {signal: "BUY"/"SELL"/"NEUTRAL", strength: 0-100}
        """
        if not self.history:
            return {"signal": "NEUTRAL", "strength": 0}
        
        latest = self.history[-1]
        imbalance = latest.imbalance
        
        # Sinyal gücü (0-100)
        strength = abs(imbalance) * 100
        
        if imbalance > 0.3:
            return {"signal": "BUY", "strength": min(strength, 100)}
        elif imbalance < -0.3:
            return {"signal": "SELL", "strength": min(strength, 100)}
        else:
            return {"signal": "NEUTRAL", "strength": strength}
    
    def get_support_resistance(self) -> Dict:
        """
        Order book'tan destek/direnç seviyeleri çıkarır
        
        Returns:
            {support_levels: [...], resistance_levels: [...]}
        """
        if not self.history:
            return {"support_levels": [], "resistance_levels": []}
        
        latest = self.history[-1]
        
        # Whale wall'lardan destek/direnç çıkar
        support_levels = [
            wall["price"] for wall in latest.whale_walls 
            if wall["side"] == "BID"
        ]
        
        resistance_levels = [
            wall["price"] for wall in latest.whale_walls 
            if wall["side"] == "ASK"
        ]
        
        return {
            "support_levels": sorted(support_levels, reverse=True)[:5],
            "resistance_levels": sorted(resistance_levels)[:5]
        }
    
    def get_summary(self) -> str:
        """Emir defteri özetini döner"""
        if not self.history:
            return "Veri yok"
        
        latest = self.history[-1]
        pressure = self.get_pressure()
        signal = self.get_imbalance_signal()
        
        summary = f"""
📊 Order Book Analizi
━━━━━━━━━━━━━━━━━━━━━
💰 Mid Price: ${latest.mid_price:,.2f}
📈 Best Bid: ${latest.best_bid:,.2f}
📉 Best Ask: ${latest.best_ask:,.2f}
📐 Spread: {latest.spread:.4f}%

📊 Hacim Analizi:
   Alış Hacmi: {latest.bid_volume:,.2f} BTC
   Satış Hacmi: {latest.ask_volume:,.2f} BTC
   Imbalance: {latest.imbalance:+.2%}

🎯 Baskı: {pressure}
📍 Sinyal: {signal['signal']} (Güç: {signal['strength']:.0f}%)

🐋 Whale Walls: {len(latest.whale_walls)} adet
"""
        return summary


if __name__ == "__main__":
    # Test için örnek veri
    sample_order_book = {
        "bids": [
            (94500.0, 5.5),
            (94490.0, 3.2),
            (94480.0, 15.0),  # Whale wall
            (94470.0, 2.1),
            (94460.0, 1.8),
        ],
        "asks": [
            (94510.0, 4.2),
            (94520.0, 2.8),
            (94530.0, 12.5),  # Whale wall
            (94540.0, 1.5),
            (94550.0, 2.0),
        ]
    }
    
    analyzer = OrderBookAnalyzer(whale_threshold=10.0)
    metrics = analyzer.analyze(sample_order_book)
    
    print(analyzer.get_summary())
    
    sr_levels = analyzer.get_support_resistance()
    print(f"\n📍 Destek Seviyeleri: {sr_levels['support_levels']}")
    print(f"📍 Direnç Seviyeleri: {sr_levels['resistance_levels']}")
