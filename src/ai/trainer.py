"""
Model Trainer
Kullanıcı etiketli veri ile model eğitimi
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json
from datetime import datetime

from .model import TradingModel, Signal


class ModelTrainer:
    """
    Kullanıcı etiketli veri ile model eğitimi
    
    Kullanıcı geçmiş verilerde "AL" veya "SAT" noktaları işaretler,
    model bu kalıpları öğrenir.
    """
    
    def __init__(self, labels_path: str = "data/user_labels.json"):
        """
        Args:
            labels_path: Kullanıcı etiketlerinin kaydedileceği dosya
        """
        self.labels_path = Path(labels_path)
        self.labels: List[Dict] = []
        self.model = TradingModel()
        
        # Etiketleri yükle
        if self.labels_path.exists():
            self._load_labels()
    
    def _load_labels(self) -> None:
        """Kaydedilmiş etiketleri yükler"""
        with open(self.labels_path, "r") as f:
            self.labels = json.load(f)
        print(f"📚 {len(self.labels)} etiket yüklendi")
    
    def _save_labels(self) -> None:
        """Etiketleri kaydeder"""
        self.labels_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.labels_path, "w") as f:
            json.dump(self.labels, f, indent=2, default=str)
        print(f"💾 {len(self.labels)} etiket kaydedildi")
    
    def add_label(
        self, 
        timestamp: str,
        signal: str,
        notes: str = ""
    ) -> None:
        """
        Kullanıcı etiketi ekler
        
        Args:
            timestamp: Mum zamanı (ISO format)
            signal: "BUY", "SELL", "STRONG_BUY", "STRONG_SELL"
            notes: Kullanıcı notları
        """
        valid_signals = ["BUY", "SELL", "STRONG_BUY", "STRONG_SELL", "NEUTRAL"]
        if signal.upper() not in valid_signals:
            raise ValueError(f"Geçersiz sinyal. Geçerli değerler: {valid_signals}")
        
        label = {
            "timestamp": timestamp,
            "signal": signal.upper(),
            "notes": notes,
            "created_at": datetime.now().isoformat()
        }
        
        self.labels.append(label)
        self._save_labels()
        print(f"✅ Etiket eklendi: {timestamp} -> {signal}")
    
    def remove_label(self, timestamp: str) -> bool:
        """Etiket kaldırır"""
        initial_count = len(self.labels)
        self.labels = [l for l in self.labels if l["timestamp"] != timestamp]
        
        if len(self.labels) < initial_count:
            self._save_labels()
            print(f"🗑️ Etiket kaldırıldı: {timestamp}")
            return True
        return False
    
    def get_labels(self) -> List[Dict]:
        """Tüm etiketleri döner"""
        return self.labels
    
    def clear_labels(self) -> None:
        """Tüm etiketleri temizler"""
        self.labels = []
        self._save_labels()
        print("🗑️ Tüm etiketler temizlendi")
    
    def prepare_training_data(
        self, 
        df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Etiketli veriyi eğitim formatına dönüştürür
        
        Args:
            df: OHLCV DataFrame (datetime index)
        
        Returns:
            (features_df, labels_series)
        """
        if not self.labels:
            raise ValueError("Eğitim için etiket yok")
        
        # DataFrame'i hazırla
        df = self.model.prepare_features(df)
        
        # Etiketleri DataFrame'e ekle
        labels_series = pd.Series(index=df.index, dtype=float)
        labels_series[:] = np.nan
        
        for label in self.labels:
            ts = pd.to_datetime(label["timestamp"])
            signal = Signal[label["signal"]].value
            
            # En yakın timestamp'i bul
            if ts in df.index:
                labels_series[ts] = signal
            else:
                # En yakın index'i bul
                idx = df.index.get_indexer([ts], method="nearest")[0]
                if 0 <= idx < len(df):
                    labels_series.iloc[idx] = signal
        
        # Sadece etiketli satırları al
        valid_idx = labels_series.notna()
        
        feature_cols = self.model.get_feature_columns()
        feature_cols = [c for c in feature_cols if c in df.columns]
        
        X = df.loc[valid_idx, feature_cols]
        y = labels_series[valid_idx]
        
        return X, y
    
    def train_from_labels(
        self, 
        df: pd.DataFrame,
        model_path: str = "models/user_trained_model.pkl"
    ) -> Dict:
        """
        Kullanıcı etiketleriyle model eğitir
        
        Args:
            df: OHLCV DataFrame
            model_path: Model kayıt yolu
        
        Returns:
            Eğitim metrikleri
        """
        if len(self.labels) < 20:
            raise ValueError(f"En az 20 etiket gerekli. Mevcut: {len(self.labels)}")
        
        X, y = self.prepare_training_data(df)
        
        print(f"📊 Eğitim verisi: {len(X)} örnek")
        print(f"📊 Sinyal dağılımı:")
        for signal in Signal:
            count = (y == signal.value).sum()
            print(f"   {signal.name}: {count}")
        
        # Model eğit
        # Burada prepare_features yeniden çağrılmamalı - X zaten hazır
        # Manuel eğitim
        from sklearn.model_selection import train_test_split
        
        valid_idx = X.notna().all(axis=1)
        X = X[valid_idx]
        y = y[valid_idx]
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, shuffle=False
        )
        
        X_train_scaled = self.model.scaler.fit_transform(X_train)
        X_test_scaled = self.model.scaler.transform(X_test)
        
        from sklearn.ensemble import GradientBoostingClassifier
        self.model.model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
        
        self.model.model.fit(X_train_scaled, y_train)
        self.model.feature_columns = list(X.columns)
        self.model.is_trained = True
        
        train_score = self.model.model.score(X_train_scaled, y_train)
        test_score = self.model.model.score(X_test_scaled, y_test)
        
        # Kaydet
        Path(model_path).parent.mkdir(parents=True, exist_ok=True)
        self.model.save(model_path)
        
        return {
            "train_accuracy": train_score,
            "test_accuracy": test_score,
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "total_labels": len(self.labels),
            "model_path": model_path
        }
    
    def interactive_labeling(
        self, 
        df: pd.DataFrame,
        start_idx: int = 0,
        count: int = 10
    ) -> None:
        """
        Interaktif etiketleme (CLI)
        
        Args:
            df: OHLCV DataFrame
            start_idx: Başlangıç index'i
            count: Kaç mum gösterilecek
        """
        print("\n" + "="*50)
        print("📝 İnteraktif Etiketleme")
        print("="*50)
        print("Komutlar: b=BUY, s=SELL, bb=STRONG_BUY, ss=STRONG_SELL, n=geç, q=çık")
        print("="*50 + "\n")
        
        for i in range(start_idx, min(start_idx + count, len(df))):
            row = df.iloc[i]
            ts = df.index[i]
            
            print(f"\n📊 Mum #{i}")
            print(f"   Zaman: {ts}")
            print(f"   Açılış: ${row['open']:,.2f}")
            print(f"   Yüksek: ${row['high']:,.2f}")
            print(f"   Düşük: ${row['low']:,.2f}")
            print(f"   Kapanış: ${row['close']:,.2f}")
            print(f"   Hacim: {row['volume']:,.2f}")
            
            # Önceki/sonraki fiyatlar
            if i > 0:
                prev_close = df.iloc[i-1]['close']
                change = (row['close'] - prev_close) / prev_close * 100
                print(f"   Değişim: {change:+.2f}%")
            
            while True:
                cmd = input("\n   Sinyal (b/s/bb/ss/n/q): ").strip().lower()
                
                if cmd == 'q':
                    print("👋 Etiketleme sonlandırıldı")
                    return
                elif cmd == 'n':
                    break
                elif cmd == 'b':
                    self.add_label(str(ts), "BUY")
                    break
                elif cmd == 's':
                    self.add_label(str(ts), "SELL")
                    break
                elif cmd == 'bb':
                    self.add_label(str(ts), "STRONG_BUY")
                    break
                elif cmd == 'ss':
                    self.add_label(str(ts), "STRONG_SELL")
                    break
                else:
                    print("   ❌ Geçersiz komut")
        
        print(f"\n✅ Etiketleme tamamlandı. Toplam etiket: {len(self.labels)}")
    
    def get_summary(self) -> str:
        """Eğitim özeti"""
        if not self.labels:
            return "Henüz etiket yok"
        
        signal_counts = {}
        for label in self.labels:
            sig = label["signal"]
            signal_counts[sig] = signal_counts.get(sig, 0) + 1
        
        summary = f"""
📚 Eğitim Verileri Özeti
━━━━━━━━━━━━━━━━━━━━━
📝 Toplam Etiket: {len(self.labels)}

📊 Sinyal Dağılımı:
"""
        for signal, count in sorted(signal_counts.items()):
            pct = count / len(self.labels) * 100
            summary += f"   {signal}: {count} ({pct:.1f}%)\n"
        
        if self.model.is_trained:
            summary += "\n✅ Model eğitilmiş durumda"
        else:
            summary += "\n⏳ Model henüz eğitilmemiş"
        
        return summary


if __name__ == "__main__":
    # Test
    trainer = ModelTrainer("data/test_labels.json")
    
    # Örnek etiketler ekle
    trainer.add_label("2024-01-01 10:00:00", "BUY", "Test al sinyali")
    trainer.add_label("2024-01-01 12:00:00", "SELL", "Test sat sinyali")
    
    print(trainer.get_summary())
