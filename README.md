# CryptoAI Trading Signal System

🤖 Yapay zeka destekli kripto trading sinyal sistemi. BTCUSDT Perpetual için gerçek zamanlı analiz ve AL/SAT sinyalleri.

## ✨ Özellikler

- 📡 **Binance Futures API** - Gerçek zamanlı veri
- 📕 **Order Book Analizi** - Whale wall tespiti, imbalance
- 📊 **Hacim Analizi** - CVD, Volume Profile, Buy/Sell ratio
- 📈 **Teknik İndikatörler** - RSI, MACD, EMA, Bollinger Bands
- 🤖 **AI Model** - Öğrenen makine öğrenmesi modeli
- 🎯 **Birleşik Sinyal** - Tüm sinyallerin ağırlıklı kombinasyonu

## 🚀 Kurulum

```bash
# Virtual environment oluştur
python -m venv venv

# Aktifleştir (Windows)
venv\Scripts\activate

# Paketleri yükle
pip install -r requirements.txt
```

## 📖 Kullanım

### Basit Analiz
```bash
python src/main.py
```

### Farklı Timeframe
```bash
python src/main.py --interval 4h
python src/main.py -i 15m
```

### AI Model ile
```bash
python src/main.py --model models/trained_model.pkl
```

## 📁 Proje Yapısı

```
crypto-ai-indicator/
├── src/
│   ├── data/
│   │   ├── binance_client.py    # Binance API
│   │   ├── orderbook.py         # Order book analizi
│   │   └── volume_analyzer.py   # Hacim analizi
│   ├── indicators/
│   │   └── technical.py         # Teknik indikatörler
│   ├── ai/
│   │   ├── model.py             # AI model
│   │   └── trainer.py           # Model eğitimi
│   └── main.py                  # Ana uygulama
├── data/                        # Veri dosyaları
├── models/                      # Eğitilmiş modeller
├── tests/                       # Testler
├── requirements.txt
└── README.md
```

## 🤖 AI Modeli Eğitme

```python
from src.ai.trainer import ModelTrainer
from src.data.binance_client import BinanceClient

# Veri çek
client = BinanceClient("BTCUSDT")
df = client.get_historical_klines(interval="1h", days=30)

# Trainer başlat
trainer = ModelTrainer()

# Etiket ekle (manuel)
trainer.add_label("2024-01-15 10:00:00", "BUY")
trainer.add_label("2024-01-15 14:00:00", "SELL")

# Model eğit (en az 20 etiket gerekli)
metrics = trainer.train_from_labels(df)
print(f"Accuracy: {metrics['test_accuracy']:.2%}")
```

## 📊 Sinyal Açıklamaları

| Sinyal | Anlam |
|--------|-------|
| 🟢🟢 STRONG_BUY | Güçlü alış sinyali |
| 🟢 BUY | Alış sinyali |
| 🟡 NEUTRAL | Nötr |
| 🔴 SELL | Satış sinyali |
| 🔴🔴 STRONG_SELL | Güçlü satış sinyali |

## ⚠️ Uyarı

Bu yazılım **eğitim amaçlıdır**. Gerçek para ile trading yapmadan önce:
- Paper trading ile test edin
- Risk yönetimi uygulayın
- Kendi araştırmanızı yapın

## 📝 Lisans

MIT License

---
Made with ❤️ for crypto traders
