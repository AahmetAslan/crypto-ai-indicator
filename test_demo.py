"""Demo test - Örnek verilerle çalışır (Binance erişimi gerekmez)"""

import pandas as pd
import numpy as np
from src.data.orderbook import OrderBookAnalyzer
from src.data.volume_analyzer import VolumeAnalyzer
from src.indicators.technical import TechnicalIndicators

print('='*50)
print('CRYPTOAI DEMO TEST')
print('='*50)

# Örnek Order Book
print('\n--- ORDER BOOK ANALİZİ ---')
sample_orderbook = {
    "bids": [
        (94500.0, 5.5),
        (94490.0, 3.2),
        (94480.0, 15.0),  # Whale wall
        (94470.0, 2.1),
        (94460.0, 12.0),  # Whale wall
    ],
    "asks": [
        (94510.0, 4.2),
        (94520.0, 2.8),
        (94530.0, 18.5),  # Whale wall
        (94540.0, 1.5),
        (94550.0, 2.0),
    ]
}

ob_analyzer = OrderBookAnalyzer(whale_threshold=10.0)
metrics = ob_analyzer.analyze(sample_orderbook)

print(f"Mid Price: ${metrics.mid_price:,.2f}")
print(f"Spread: {metrics.spread:.4f}%")
print(f"Bid Volume: {metrics.bid_volume:.2f} BTC")
print(f"Ask Volume: {metrics.ask_volume:.2f} BTC")
print(f"Imbalance: {metrics.imbalance:+.2%}")

signal = ob_analyzer.get_imbalance_signal()
emoji = "🟢" if signal["signal"] == "BUY" else "🔴" if signal["signal"] == "SELL" else "🟡"
print(f"{emoji} Order Book Sinyal: {signal['signal']} (Güç: {signal['strength']:.0f}%)")

# Whale Walls
print("\nWhale Walls:")
for wall in metrics.whale_walls:
    side_emoji = "🟢" if wall["side"] == "BID" else "🔴"
    print(f"  {side_emoji} {wall['side']}: ${wall['price']:,.0f} - {wall['quantity']:.1f} BTC (${wall['value_usd']:,.0f})")

# Örnek OHLCV verisi oluştur
print('\n--- TEKNİK ANALİZ ---')
np.random.seed(42)
dates = pd.date_range(start="2024-01-01", periods=200, freq="1H")
price = 94000 + np.cumsum(np.random.randn(200) * 100)

df = pd.DataFrame({
    "open": price,
    "high": price + np.random.uniform(50, 200, 200),
    "low": price - np.random.uniform(50, 200, 200),
    "close": price + np.random.randn(200) * 50,
    "volume": np.random.uniform(100, 500, 200),
    "taker_buy_volume": np.random.uniform(50, 250, 200)
}, index=dates)

indicators = TechnicalIndicators()
signals = indicators.get_signals(df)

for name, sig in signals.items():
    emoji = "🟢" if sig.signal == "BUY" else "🔴" if sig.signal == "SELL" else "🟡"
    print(f"{emoji} {name}: {sig.signal} (Güç: {sig.strength:.0f}%)")

combined, conf = indicators.get_combined_signal(df)
combined_emoji = "🟢🟢" if combined == "STRONG_BUY" else "🟢" if combined == "BUY" else "🔴🔴" if combined == "STRONG_SELL" else "🔴" if combined == "SELL" else "🟡"

print(f"\n{'='*50}")
print(f"{combined_emoji} BİRLEŞİK SİNYAL: {combined}")
print(f"📊 Güven: {conf:.0f}%")
print(f"{'='*50}")

# Hacim Analizi
print('\n--- HACİM ANALİZİ ---')
vol_analyzer = VolumeAnalyzer()
vol_metrics = vol_analyzer.analyze(df)
vol_signal = vol_analyzer.get_signal(df)

print(f"Toplam Hacim: {vol_metrics.total_volume:.2f} BTC")
print(f"Buy/Sell Ratio: {vol_metrics.buy_sell_ratio:.2f}")
print(f"Volume Spike: {'🔥 EVET' if vol_metrics.volume_spike else 'Hayır'}")
print(f"Hacim Sinyali: {vol_signal.value}")

print('\n✅ Demo testi başarılı!')
