"""Test script - Binance'den canlı veri çekip analiz eder"""

from src.data.binance_client import BinanceClient
from src.data.orderbook import OrderBookAnalyzer
from src.data.volume_analyzer import VolumeAnalyzer
from src.indicators.technical import TechnicalIndicators

client = BinanceClient('BTCUSDT')

# Ticker
print('='*50)
print('BTCUSDT PERPETUAL - CANLI VERILER')
print('='*50)

ticker = client.get_ticker_24h()
print(f"Fiyat: ${ticker['price']:,.2f}")
print(f"24h Degisim: {ticker['price_change_percent']:+.2f}%")
print(f"24h Hacim: ${ticker['quote_volume_24h']:,.0f}")

# Funding
funding = client.get_funding_rate()
print(f"Funding Rate: {funding['funding_rate']*100:.4f}%")

# Long/Short
ls = client.get_long_short_ratio()
print(f"Long/Short: {ls['long_short_ratio']:.2f}")

# Order Book
print('\n--- ORDER BOOK ---')
ob = client.get_order_book(100)
analyzer = OrderBookAnalyzer()
metrics = analyzer.analyze(ob)
print(f"Bid Volume: {metrics.bid_volume:.2f} BTC")
print(f"Ask Volume: {metrics.ask_volume:.2f} BTC")
print(f"Imbalance: {metrics.imbalance:+.2%}")
signal = analyzer.get_imbalance_signal()
print(f"Order Book Sinyal: {signal['signal']} ({signal['strength']:.0f}%)")

# Whales
if metrics.whale_walls:
    print("\nWhale Walls:")
    for wall in metrics.whale_walls[:3]:
        print(f"  {wall['side']}: ${wall['price']:,.0f} - {wall['quantity']:.2f} BTC")

# Klines ve Indicators
print('\n--- TEKNIK ANALIZ ---')
klines = client.get_klines('1h', 200)
indicators = TechnicalIndicators()

signals = indicators.get_signals(klines)
for name, sig in signals.items():
    emoji = 'BUY' if sig.signal == 'BUY' else 'SELL' if sig.signal == 'SELL' else 'NEUTRAL'
    print(f"{name}: {emoji} ({sig.strength:.0f}%)")

combined, conf = indicators.get_combined_signal(klines)
print(f"\n=== BIRLESIK SINYAL: {combined} (Guven: {conf:.0f}%) ===")
