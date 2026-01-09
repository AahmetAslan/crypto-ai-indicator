"""
Trading Model
Makine öğrenimi modeli ile al/sat sinyalleri
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import pickle
from pathlib import Path
from enum import Enum

# ML imports
try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False


class Signal(Enum):
    """Trading sinyalleri"""
    STRONG_BUY = 2
    BUY = 1
    NEUTRAL = 0
    SELL = -1
    STRONG_SELL = -2


@dataclass
class Prediction:
    """Model tahmini"""
    signal: Signal
    confidence: float
    probabilities: Dict[str, float]
    features_used: List[str]


class TradingModel:
    """AI Trading Model"""
    
    def __init__(self, model_path: Optional[str] = None):
        """
        Args:
            model_path: Kaydedilmiş model yolu (opsiyonel)
        """
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn yüklü değil. 'pip install scikit-learn' çalıştırın.")
        
        self.model = None
        self.scaler = StandardScaler()
        self.feature_columns: List[str] = []
        self.is_trained = False
        
        if model_path and Path(model_path).exists():
            self.load(model_path)
    
    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Model için feature'ları hazırlar
        
        Args:
            df: OHLCV + indikatörler içeren DataFrame
        
        Returns:
            Feature DataFrame
        """
        df = df.copy()
        
        # Temel fiyat özellikleri
        df["returns"] = df["close"].pct_change()
        df["returns_2"] = df["close"].pct_change(2)
        df["returns_5"] = df["close"].pct_change(5)
        df["returns_10"] = df["close"].pct_change(10)
        
        # Volatilite
        df["volatility_5"] = df["returns"].rolling(5).std()
        df["volatility_20"] = df["returns"].rolling(20).std()
        
        # Hacim özellikleri
        if "volume" in df.columns:
            df["volume_sma_10"] = df["volume"].rolling(10).mean()
            df["volume_ratio"] = df["volume"] / df["volume_sma_10"]
        
        # Fiyat pozisyonu
        df["high_low_ratio"] = (df["close"] - df["low"]) / (df["high"] - df["low"] + 1e-10)
        
        # Momentum
        df["momentum_5"] = df["close"] - df["close"].shift(5)
        df["momentum_10"] = df["close"] - df["close"].shift(10)
        
        # RSI (basit versiyon)
        delta = df["close"].diff()
        gain = delta.where(delta > 0, 0).rolling(14).mean()
        loss = -delta.where(delta < 0, 0).rolling(14).mean()
        rs = gain / (loss + 1e-10)
        df["rsi"] = 100 - (100 / (1 + rs))
        
        # MACD
        ema_12 = df["close"].ewm(span=12).mean()
        ema_26 = df["close"].ewm(span=26).mean()
        df["macd"] = ema_12 - ema_26
        df["macd_signal"] = df["macd"].ewm(span=9).mean()
        df["macd_hist"] = df["macd"] - df["macd_signal"]
        
        # Bollinger Bands
        sma_20 = df["close"].rolling(20).mean()
        std_20 = df["close"].rolling(20).std()
        df["bb_upper"] = sma_20 + (2 * std_20)
        df["bb_lower"] = sma_20 - (2 * std_20)
        df["bb_position"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-10)
        
        # EMA'lar
        df["ema_9"] = df["close"].ewm(span=9).mean()
        df["ema_21"] = df["close"].ewm(span=21).mean()
        df["ema_cross"] = df["ema_9"] - df["ema_21"]
        
        # Trend göstergeleri
        df["above_ema_9"] = (df["close"] > df["ema_9"]).astype(int)
        df["above_ema_21"] = (df["close"] > df["ema_21"]).astype(int)
        
        return df
    
    def get_feature_columns(self) -> List[str]:
        """Feature sütun isimlerini döner"""
        return [
            "returns", "returns_2", "returns_5", "returns_10",
            "volatility_5", "volatility_20",
            "volume_ratio",
            "high_low_ratio",
            "momentum_5", "momentum_10",
            "rsi",
            "macd", "macd_signal", "macd_hist",
            "bb_position",
            "ema_cross",
            "above_ema_9", "above_ema_21"
        ]
    
    def create_labels(
        self, 
        df: pd.DataFrame, 
        lookahead: int = 5,
        threshold: float = 0.01
    ) -> pd.Series:
        """
        Eğitim için label oluşturur
        
        Args:
            df: OHLCV DataFrame
            lookahead: Kaç bar sonraya bakılacak
            threshold: Al/sat eşiği (%)
        
        Returns:
            Label Series
        """
        future_returns = df["close"].shift(-lookahead) / df["close"] - 1
        
        labels = pd.Series(index=df.index, dtype=int)
        labels[future_returns > threshold * 2] = Signal.STRONG_BUY.value
        labels[(future_returns > threshold) & (future_returns <= threshold * 2)] = Signal.BUY.value
        labels[(future_returns >= -threshold) & (future_returns <= threshold)] = Signal.NEUTRAL.value
        labels[(future_returns < -threshold) & (future_returns >= -threshold * 2)] = Signal.SELL.value
        labels[future_returns < -threshold * 2] = Signal.STRONG_SELL.value
        
        return labels
    
    def train(
        self, 
        df: pd.DataFrame,
        lookahead: int = 5,
        threshold: float = 0.01,
        test_size: float = 0.2
    ) -> Dict:
        """
        Modeli eğitir
        
        Args:
            df: OHLCV DataFrame
            lookahead: Kaç bar sonraya bakılacak
            threshold: Al/sat eşiği
            test_size: Test seti oranı
        
        Returns:
            Eğitim metrikleri
        """
        # Feature hazırla
        df = self.prepare_features(df)
        
        # Label oluştur
        labels = self.create_labels(df, lookahead, threshold)
        
        # Feature sütunları
        feature_cols = self.get_feature_columns()
        self.feature_columns = [col for col in feature_cols if col in df.columns]
        
        # NaN'ları temizle
        valid_idx = df[self.feature_columns].notna().all(axis=1) & labels.notna()
        X = df.loc[valid_idx, self.feature_columns]
        y = labels[valid_idx]
        
        if len(X) < 100:
            raise ValueError("Eğitim için yeterli veri yok (minimum 100 satır)")
        
        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=False
        )
        
        # Scale
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Model
        self.model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
        
        self.model.fit(X_train_scaled, y_train)
        self.is_trained = True
        
        # Metrikler
        train_score = self.model.score(X_train_scaled, y_train)
        test_score = self.model.score(X_test_scaled, y_test)
        
        # Feature importance
        feature_importance = dict(zip(
            self.feature_columns,
            self.model.feature_importances_
        ))
        
        return {
            "train_accuracy": train_score,
            "test_accuracy": test_score,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "feature_importance": feature_importance,
            "classes": list(self.model.classes_)
        }
    
    def predict(self, df: pd.DataFrame) -> Prediction:
        """
        Tahmin yapar
        
        Args:
            df: OHLCV DataFrame
        
        Returns:
            Prediction
        """
        if not self.is_trained:
            raise ValueError("Model henüz eğitilmemiş")
        
        # Feature hazırla
        df = self.prepare_features(df)
        
        # Son satır için tahmin
        X = df[self.feature_columns].iloc[[-1]]
        
        if X.isna().any().any():
            return Prediction(
                signal=Signal.NEUTRAL,
                confidence=0,
                probabilities={},
                features_used=self.feature_columns
            )
        
        X_scaled = self.scaler.transform(X)
        
        # Tahmin
        pred = self.model.predict(X_scaled)[0]
        proba = self.model.predict_proba(X_scaled)[0]
        
        # Signal enum'a çevir
        signal = Signal(pred)
        
        # Confidence
        confidence = max(proba) * 100
        
        # Olasılıklar
        probabilities = {
            Signal(c).name: p * 100 
            for c, p in zip(self.model.classes_, proba)
        }
        
        return Prediction(
            signal=signal,
            confidence=confidence,
            probabilities=probabilities,
            features_used=self.feature_columns
        )
    
    def save(self, path: str) -> None:
        """Modeli kaydeder"""
        data = {
            "model": self.model,
            "scaler": self.scaler,
            "feature_columns": self.feature_columns,
            "is_trained": self.is_trained
        }
        
        with open(path, "wb") as f:
            pickle.dump(data, f)
        
        print(f"Model kaydedildi: {path}")
    
    def load(self, path: str) -> None:
        """Modeli yükler"""
        with open(path, "rb") as f:
            data = pickle.load(f)
        
        self.model = data["model"]
        self.scaler = data["scaler"]
        self.feature_columns = data["feature_columns"]
        self.is_trained = data["is_trained"]
        
        print(f"Model yüklendi: {path}")
    
    def get_summary(self, prediction: Prediction) -> str:
        """Tahmin özeti"""
        signal_emoji = {
            Signal.STRONG_BUY: "🟢🟢",
            Signal.BUY: "🟢",
            Signal.NEUTRAL: "🟡",
            Signal.SELL: "🔴",
            Signal.STRONG_SELL: "🔴🔴"
        }
        
        emoji = signal_emoji.get(prediction.signal, "❓")
        
        summary = f"""
🤖 AI Model Tahmini
━━━━━━━━━━━━━━━━━━━━━
{emoji} Sinyal: {prediction.signal.name}
📊 Güven: {prediction.confidence:.1f}%

📈 Olasılıklar:
"""
        for name, prob in sorted(prediction.probabilities.items(), key=lambda x: -x[1]):
            summary += f"   {name}: {prob:.1f}%\n"
        
        return summary


if __name__ == "__main__":
    # Test
    np.random.seed(42)
    dates = pd.date_range(start="2024-01-01", periods=500, freq="1H")
    
    price = 94000 + np.cumsum(np.random.randn(500) * 100)
    
    df = pd.DataFrame({
        "open": price,
        "high": price + np.random.uniform(50, 200, 500),
        "low": price - np.random.uniform(50, 200, 500),
        "close": price + np.random.randn(500) * 50,
        "volume": np.random.uniform(100, 500, 500)
    }, index=dates)
    
    model = TradingModel()
    
    print("📚 Model eğitiliyor...")
    metrics = model.train(df, lookahead=5, threshold=0.005)
    
    print(f"\n📊 Eğitim Sonuçları:")
    print(f"   Train Accuracy: {metrics['train_accuracy']:.2%}")
    print(f"   Test Accuracy: {metrics['test_accuracy']:.2%}")
    
    print("\n🔮 Tahmin yapılıyor...")
    prediction = model.predict(df)
    print(model.get_summary(prediction))
