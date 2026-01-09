"""
Technical Indicators
RSI, MACD, EMA, Bollinger Bands ve diğer teknik indikatörler
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class IndicatorSignal:
    """İndikatör sinyali"""
    name: str
    value: float
    signal: str  # "BUY", "SELL", "NEUTRAL"
    strength: float  # 0-100


class TechnicalIndicators:
    """Teknik indikatör hesaplama sınıfı"""
    
    def __init__(self):
        self.signals: Dict[str, IndicatorSignal] = {}
    
    # ============================================
    # TREND İNDİKATÖRLERİ
    # ============================================
    
    def ema(self, series: pd.Series, period: int = 20) -> pd.Series:
        """
        Exponential Moving Average (Üssel Hareketli Ortalama)
        """
        return series.ewm(span=period, adjust=False).mean()
    
    def sma(self, series: pd.Series, period: int = 20) -> pd.Series:
        """
        Simple Moving Average (Basit Hareketli Ortalama)
        """
        return series.rolling(window=period).mean()
    
    def macd(
        self, 
        close: pd.Series, 
        fast: int = 12, 
        slow: int = 26, 
        signal: int = 9
    ) -> Dict[str, pd.Series]:
        """
        MACD (Moving Average Convergence Divergence)
        
        Returns:
            {macd, signal, histogram}
        """
        ema_fast = self.ema(close, fast)
        ema_slow = self.ema(close, slow)
        
        macd_line = ema_fast - ema_slow
        signal_line = self.ema(macd_line, signal)
        histogram = macd_line - signal_line
        
        return {
            "macd": macd_line,
            "signal": signal_line,
            "histogram": histogram
        }
    
    def supertrend(
        self, 
        df: pd.DataFrame, 
        period: int = 10, 
        multiplier: float = 3.0
    ) -> pd.DataFrame:
        """
        SuperTrend indikatörü
        """
        df = df.copy()
        
        # ATR hesapla
        df["atr"] = self.atr(df, period)
        
        # Basic upper/lower bands
        hl2 = (df["high"] + df["low"]) / 2
        df["basic_ub"] = hl2 + (multiplier * df["atr"])
        df["basic_lb"] = hl2 - (multiplier * df["atr"])
        
        # Final bands
        df["final_ub"] = 0.0
        df["final_lb"] = 0.0
        df["supertrend"] = 0.0
        df["direction"] = 1
        
        for i in range(period, len(df)):
            # Upper band
            if df["basic_ub"].iloc[i] < df["final_ub"].iloc[i-1] or df["close"].iloc[i-1] > df["final_ub"].iloc[i-1]:
                df.loc[df.index[i], "final_ub"] = df["basic_ub"].iloc[i]
            else:
                df.loc[df.index[i], "final_ub"] = df["final_ub"].iloc[i-1]
            
            # Lower band
            if df["basic_lb"].iloc[i] > df["final_lb"].iloc[i-1] or df["close"].iloc[i-1] < df["final_lb"].iloc[i-1]:
                df.loc[df.index[i], "final_lb"] = df["basic_lb"].iloc[i]
            else:
                df.loc[df.index[i], "final_lb"] = df["final_lb"].iloc[i-1]
            
            # Supertrend
            if df["close"].iloc[i] <= df["final_ub"].iloc[i]:
                df.loc[df.index[i], "supertrend"] = df["final_ub"].iloc[i]
                df.loc[df.index[i], "direction"] = -1
            else:
                df.loc[df.index[i], "supertrend"] = df["final_lb"].iloc[i]
                df.loc[df.index[i], "direction"] = 1
        
        return df[["supertrend", "direction"]]
    
    # ============================================
    # MOMENTUM İNDİKATÖRLERİ
    # ============================================
    
    def rsi(self, close: pd.Series, period: int = 14) -> pd.Series:
        """
        Relative Strength Index (RSI)
        """
        delta = close.diff()
        
        gain = delta.where(delta > 0, 0)
        loss = -delta.where(delta < 0, 0)
        
        avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
        
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        
        return rsi
    
    def stochastic(
        self, 
        df: pd.DataFrame, 
        k_period: int = 14, 
        d_period: int = 3
    ) -> Dict[str, pd.Series]:
        """
        Stochastic Oscillator
        """
        low_min = df["low"].rolling(window=k_period).min()
        high_max = df["high"].rolling(window=k_period).max()
        
        k = 100 * (df["close"] - low_min) / (high_max - low_min)
        d = k.rolling(window=d_period).mean()
        
        return {"k": k, "d": d}
    
    def cci(self, df: pd.DataFrame, period: int = 20) -> pd.Series:
        """
        Commodity Channel Index (CCI)
        """
        tp = (df["high"] + df["low"] + df["close"]) / 3
        sma_tp = tp.rolling(window=period).mean()
        mad = tp.rolling(window=period).apply(lambda x: np.abs(x - x.mean()).mean())
        
        cci = (tp - sma_tp) / (0.015 * mad)
        return cci
    
    # ============================================
    # VOLATİLİTE İNDİKATÖRLERİ
    # ============================================
    
    def atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        """
        Average True Range (ATR)
        """
        high = df["high"]
        low = df["low"]
        close = df["close"].shift(1)
        
        tr1 = high - low
        tr2 = abs(high - close)
        tr3 = abs(low - close)
        
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1/period, min_periods=period).mean()
        
        return atr
    
    def bollinger_bands(
        self, 
        close: pd.Series, 
        period: int = 20, 
        std_dev: float = 2.0
    ) -> Dict[str, pd.Series]:
        """
        Bollinger Bands
        """
        sma = self.sma(close, period)
        std = close.rolling(window=period).std()
        
        upper = sma + (std * std_dev)
        lower = sma - (std * std_dev)
        
        # %B hesapla (fiyatın band içindeki konumu)
        percent_b = (close - lower) / (upper - lower)
        
        # Bandwidth
        bandwidth = (upper - lower) / sma * 100
        
        return {
            "upper": upper,
            "middle": sma,
            "lower": lower,
            "percent_b": percent_b,
            "bandwidth": bandwidth
        }
    
    def keltner_channel(
        self, 
        df: pd.DataFrame, 
        period: int = 20, 
        multiplier: float = 2.0
    ) -> Dict[str, pd.Series]:
        """
        Keltner Channel
        """
        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        middle = self.ema(typical_price, period)
        atr = self.atr(df, period)
        
        upper = middle + (multiplier * atr)
        lower = middle - (multiplier * atr)
        
        return {
            "upper": upper,
            "middle": middle,
            "lower": lower
        }
    
    # ============================================
    # HACİM İNDİKATÖRLERİ
    # ============================================
    
    def obv(self, df: pd.DataFrame) -> pd.Series:
        """
        On Balance Volume (OBV)
        """
        obv = pd.Series(index=df.index, dtype=float)
        obv.iloc[0] = df["volume"].iloc[0]
        
        for i in range(1, len(df)):
            if df["close"].iloc[i] > df["close"].iloc[i-1]:
                obv.iloc[i] = obv.iloc[i-1] + df["volume"].iloc[i]
            elif df["close"].iloc[i] < df["close"].iloc[i-1]:
                obv.iloc[i] = obv.iloc[i-1] - df["volume"].iloc[i]
            else:
                obv.iloc[i] = obv.iloc[i-1]
        
        return obv
    
    def vwap(self, df: pd.DataFrame) -> pd.Series:
        """
        Volume Weighted Average Price (VWAP)
        """
        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        vwap = (typical_price * df["volume"]).cumsum() / df["volume"].cumsum()
        return vwap
    
    # ============================================
    # SİNYAL ÜRETİMİ
    # ============================================
    
    def calculate_all(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Tüm indikatörleri hesaplar
        """
        df = df.copy()
        
        # Trend
        df["ema_9"] = self.ema(df["close"], 9)
        df["ema_21"] = self.ema(df["close"], 21)
        df["ema_50"] = self.ema(df["close"], 50)
        df["sma_200"] = self.sma(df["close"], 200)
        
        # MACD
        macd = self.macd(df["close"])
        df["macd"] = macd["macd"]
        df["macd_signal"] = macd["signal"]
        df["macd_histogram"] = macd["histogram"]
        
        # RSI
        df["rsi"] = self.rsi(df["close"])
        
        # Stochastic
        stoch = self.stochastic(df)
        df["stoch_k"] = stoch["k"]
        df["stoch_d"] = stoch["d"]
        
        # Bollinger Bands
        bb = self.bollinger_bands(df["close"])
        df["bb_upper"] = bb["upper"]
        df["bb_middle"] = bb["middle"]
        df["bb_lower"] = bb["lower"]
        df["bb_percent_b"] = bb["percent_b"]
        
        # ATR
        df["atr"] = self.atr(df)
        
        # OBV
        df["obv"] = self.obv(df)
        
        # VWAP
        df["vwap"] = self.vwap(df)
        
        return df
    
    def get_signals(self, df: pd.DataFrame) -> Dict[str, IndicatorSignal]:
        """
        Tüm indikatörlerden sinyaller üretir
        """
        if df.empty or len(df) < 50:
            return {}
        
        df = self.calculate_all(df)
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        
        signals = {}
        
        # RSI sinyali
        rsi_val = latest["rsi"]
        if rsi_val < 30:
            rsi_signal = "BUY"
            rsi_strength = (30 - rsi_val) * 3.33
        elif rsi_val > 70:
            rsi_signal = "SELL"
            rsi_strength = (rsi_val - 70) * 3.33
        else:
            rsi_signal = "NEUTRAL"
            rsi_strength = 0
        
        signals["RSI"] = IndicatorSignal("RSI", rsi_val, rsi_signal, min(rsi_strength, 100))
        
        # MACD sinyali
        macd_val = latest["macd"]
        macd_signal_val = latest["macd_signal"]
        macd_hist = latest["macd_histogram"]
        prev_hist = prev["macd_histogram"]
        
        if macd_hist > 0 and prev_hist <= 0:
            macd_sig = "BUY"
            macd_str = 80
        elif macd_hist < 0 and prev_hist >= 0:
            macd_sig = "SELL"
            macd_str = 80
        elif macd_hist > 0:
            macd_sig = "BUY"
            macd_str = 40
        elif macd_hist < 0:
            macd_sig = "SELL"
            macd_str = 40
        else:
            macd_sig = "NEUTRAL"
            macd_str = 0
        
        signals["MACD"] = IndicatorSignal("MACD", macd_hist, macd_sig, macd_str)
        
        # EMA crossover sinyali
        if latest["ema_9"] > latest["ema_21"] and prev["ema_9"] <= prev["ema_21"]:
            ema_sig = "BUY"
            ema_str = 90
        elif latest["ema_9"] < latest["ema_21"] and prev["ema_9"] >= prev["ema_21"]:
            ema_sig = "SELL"
            ema_str = 90
        elif latest["ema_9"] > latest["ema_21"]:
            ema_sig = "BUY"
            ema_str = 50
        else:
            ema_sig = "SELL"
            ema_str = 50
        
        signals["EMA_CROSS"] = IndicatorSignal("EMA_CROSS", latest["ema_9"] - latest["ema_21"], ema_sig, ema_str)
        
        # Bollinger Bands sinyali
        bb_pct = latest["bb_percent_b"]
        if bb_pct < 0:
            bb_sig = "BUY"
            bb_str = min(abs(bb_pct) * 100, 100)
        elif bb_pct > 1:
            bb_sig = "SELL"
            bb_str = min((bb_pct - 1) * 100, 100)
        else:
            bb_sig = "NEUTRAL"
            bb_str = 0
        
        signals["BB"] = IndicatorSignal("BB", bb_pct, bb_sig, bb_str)
        
        self.signals = signals
        return signals
    
    def get_combined_signal(self, df: pd.DataFrame) -> Tuple[str, float]:
        """
        Tüm sinyalleri birleştirip tek sinyal üretir
        
        Returns:
            (signal, confidence) - signal: "BUY"/"SELL"/"NEUTRAL", confidence: 0-100
        """
        signals = self.get_signals(df)
        
        if not signals:
            return "NEUTRAL", 0
        
        buy_score = 0
        sell_score = 0
        total_weight = 0
        
        weights = {
            "RSI": 1.0,
            "MACD": 1.5,
            "EMA_CROSS": 1.2,
            "BB": 0.8
        }
        
        for name, signal in signals.items():
            weight = weights.get(name, 1.0)
            total_weight += weight
            
            if signal.signal == "BUY":
                buy_score += signal.strength * weight
            elif signal.signal == "SELL":
                sell_score += signal.strength * weight
        
        # Normalize
        if total_weight > 0:
            buy_score /= total_weight
            sell_score /= total_weight
        
        if buy_score > sell_score and buy_score > 30:
            return "BUY", buy_score
        elif sell_score > buy_score and sell_score > 30:
            return "SELL", sell_score
        else:
            return "NEUTRAL", max(buy_score, sell_score)
    
    def get_summary(self, df: pd.DataFrame) -> str:
        """İndikatör özeti"""
        signals = self.get_signals(df)
        combined, confidence = self.get_combined_signal(df)
        
        if not signals:
            return "Yeterli veri yok"
        
        summary = """
📊 Teknik Analiz Özeti
━━━━━━━━━━━━━━━━━━━━━
"""
        for name, sig in signals.items():
            emoji = "🟢" if sig.signal == "BUY" else "🔴" if sig.signal == "SELL" else "🟡"
            summary += f"{emoji} {name}: {sig.signal} (Güç: {sig.strength:.0f}%)\n"
        
        combined_emoji = "🟢" if combined == "BUY" else "🔴" if combined == "SELL" else "🟡"
        summary += f"""
━━━━━━━━━━━━━━━━━━━━━
{combined_emoji} TOPLAM SİNYAL: {combined}
📊 Güven: {confidence:.0f}%
"""
        return summary


if __name__ == "__main__":
    # Test için örnek veri
    np.random.seed(42)
    dates = pd.date_range(start="2024-01-01", periods=100, freq="1H")
    
    price = 94000 + np.cumsum(np.random.randn(100) * 100)
    
    df = pd.DataFrame({
        "open": price,
        "high": price + np.random.uniform(50, 200, 100),
        "low": price - np.random.uniform(50, 200, 100),
        "close": price + np.random.randn(100) * 50,
        "volume": np.random.uniform(100, 500, 100)
    }, index=dates)
    
    indicators = TechnicalIndicators()
    print(indicators.get_summary(df))
