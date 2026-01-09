"""
CryptoAI Trading Signal System
Ana uygulama
"""

import sys
from pathlib import Path
from typing import Optional
from datetime import datetime

# Rich for beautiful CLI output
try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.live import Live
    from rich import print as rprint
    RICH_AVAILABLE = True
except ImportError:
    RICH_AVAILABLE = False
    print("Rich yüklü değil. Basit çıktı kullanılacak.")

# Local imports
from data.binance_client import BinanceClient
from data.orderbook import OrderBookAnalyzer
from data.volume_analyzer import VolumeAnalyzer
from indicators.technical import TechnicalIndicators
from ai.model import TradingModel, Signal


class CryptoAI:
    """Ana uygulama sınıfı"""
    
    def __init__(
        self, 
        symbol: str = "BTCUSDT",
        model_path: Optional[str] = None
    ):
        """
        Args:
            symbol: İşlem çifti
            model_path: Eğitilmiş model yolu
        """
        self.symbol = symbol
        
        # Modüller
        self.binance = BinanceClient(symbol)
        self.orderbook_analyzer = OrderBookAnalyzer()
        self.volume_analyzer = VolumeAnalyzer()
        self.indicators = TechnicalIndicators()
        
        # AI Model
        self.model = None
        if model_path and Path(model_path).exists():
            self.model = TradingModel(model_path)
        
        # Console
        if RICH_AVAILABLE:
            self.console = Console()
    
    def analyze(self, interval: str = "1h", limit: int = 100) -> dict:
        """
        Tam analiz yapar
        
        Args:
            interval: Zaman aralığı
            limit: Mum sayısı
        
        Returns:
            Analiz sonuçları
        """
        results = {}
        
        # 1. Fiyat verileri
        try:
            klines = self.binance.get_klines(interval=interval, limit=limit)
            results["klines"] = klines
            results["current_price"] = klines["close"].iloc[-1]
        except Exception as e:
            results["error"] = f"Klines hatası: {e}"
            return results
        
        # 2. 24h Ticker
        try:
            ticker = self.binance.get_ticker_24h()
            results["ticker"] = ticker
        except Exception as e:
            results["ticker_error"] = str(e)
        
        # 3. Order Book
        try:
            orderbook = self.binance.get_order_book(limit=100)
            ob_metrics = self.orderbook_analyzer.analyze(orderbook)
            results["orderbook"] = ob_metrics
            results["orderbook_signal"] = self.orderbook_analyzer.get_imbalance_signal()
        except Exception as e:
            results["orderbook_error"] = str(e)
        
        # 4. Hacim Analizi
        try:
            volume_metrics = self.volume_analyzer.analyze(klines)
            results["volume"] = volume_metrics
            results["volume_signal"] = self.volume_analyzer.get_signal(klines).value
        except Exception as e:
            results["volume_error"] = str(e)
        
        # 5. Teknik İndikatörler
        try:
            indicator_signals = self.indicators.get_signals(klines)
            combined_signal, confidence = self.indicators.get_combined_signal(klines)
            results["indicators"] = indicator_signals
            results["indicator_signal"] = combined_signal
            results["indicator_confidence"] = confidence
        except Exception as e:
            results["indicator_error"] = str(e)
        
        # 6. Funding Rate
        try:
            funding = self.binance.get_funding_rate()
            results["funding"] = funding
        except Exception as e:
            results["funding_error"] = str(e)
        
        # 7. Long/Short Ratio
        try:
            ls_ratio = self.binance.get_long_short_ratio()
            results["long_short_ratio"] = ls_ratio
        except Exception as e:
            results["ls_error"] = str(e)
        
        # 8. Open Interest
        try:
            oi = self.binance.get_open_interest()
            results["open_interest"] = oi
        except Exception as e:
            results["oi_error"] = str(e)
        
        # 9. AI Model Tahmini
        if self.model and self.model.is_trained:
            try:
                prediction = self.model.predict(klines)
                results["ai_prediction"] = prediction
            except Exception as e:
                results["ai_error"] = str(e)
        
        # 10. Birleşik Sinyal
        results["combined_signal"] = self._calculate_combined_signal(results)
        
        return results
    
    def _calculate_combined_signal(self, results: dict) -> dict:
        """Tüm sinyalleri birleştirir"""
        signals = []
        weights = []
        
        # Order book sinyali
        if "orderbook_signal" in results:
            ob_sig = results["orderbook_signal"]
            if ob_sig["signal"] == "BUY":
                signals.append(1)
            elif ob_sig["signal"] == "SELL":
                signals.append(-1)
            else:
                signals.append(0)
            weights.append(0.2)
        
        # Hacim sinyali
        if "volume_signal" in results:
            vol_sig = results["volume_signal"]
            if "BUY" in vol_sig:
                signals.append(1 if "STRONG" not in vol_sig else 2)
            elif "SELL" in vol_sig:
                signals.append(-1 if "STRONG" not in vol_sig else -2)
            else:
                signals.append(0)
            weights.append(0.2)
        
        # Teknik indikatör sinyali
        if "indicator_signal" in results:
            ind_sig = results["indicator_signal"]
            if ind_sig == "BUY":
                signals.append(1)
            elif ind_sig == "SELL":
                signals.append(-1)
            else:
                signals.append(0)
            weights.append(0.3)
        
        # AI model sinyali
        if "ai_prediction" in results:
            ai_pred = results["ai_prediction"]
            signals.append(ai_pred.signal.value)
            weights.append(0.3)
        
        if not signals:
            return {"signal": "NEUTRAL", "score": 0, "confidence": 0}
        
        # Ağırlıklı ortalama
        total_weight = sum(weights)
        weighted_score = sum(s * w for s, w in zip(signals, weights)) / total_weight
        
        # Sinyal belirleme
        if weighted_score >= 1.5:
            signal = "STRONG_BUY"
        elif weighted_score >= 0.5:
            signal = "BUY"
        elif weighted_score <= -1.5:
            signal = "STRONG_SELL"
        elif weighted_score <= -0.5:
            signal = "SELL"
        else:
            signal = "NEUTRAL"
        
        confidence = min(abs(weighted_score) * 50, 100)
        
        return {
            "signal": signal,
            "score": weighted_score,
            "confidence": confidence
        }
    
    def print_analysis(self, results: dict) -> None:
        """Analiz sonuçlarını yazdırır"""
        if RICH_AVAILABLE:
            self._print_rich(results)
        else:
            self._print_simple(results)
    
    def _print_rich(self, results: dict) -> None:
        """Rich ile güzel çıktı"""
        console = self.console
        
        # Başlık
        console.print(Panel.fit(
            f"[bold cyan]🤖 CryptoAI Trading Signal System[/bold cyan]\n"
            f"[dim]{self.symbol} | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}[/dim]",
            border_style="cyan"
        ))
        
        # Fiyat Tablosu
        if "ticker" in results:
            t = results["ticker"]
            price_table = Table(title="💰 Fiyat Bilgileri", show_header=False)
            price_table.add_column("Metrik", style="cyan")
            price_table.add_column("Değer", justify="right")
            
            change_color = "green" if t["price_change_percent"] >= 0 else "red"
            
            price_table.add_row("Fiyat", f"${t['price']:,.2f}")
            price_table.add_row("24h Değişim", f"[{change_color}]{t['price_change_percent']:+.2f}%[/{change_color}]")
            price_table.add_row("24h Yüksek", f"${t['high_24h']:,.2f}")
            price_table.add_row("24h Düşük", f"${t['low_24h']:,.2f}")
            price_table.add_row("24h Hacim", f"${t['quote_volume_24h']:,.0f}")
            
            console.print(price_table)
        
        # Sinyal Tablosu
        signal_table = Table(title="📊 Sinyaller", show_header=True)
        signal_table.add_column("Kaynak", style="cyan")
        signal_table.add_column("Sinyal", justify="center")
        signal_table.add_column("Güç", justify="right")
        
        def signal_color(sig):
            if "BUY" in sig:
                return f"[green]{sig}[/green]"
            elif "SELL" in sig:
                return f"[red]{sig}[/red]"
            return f"[yellow]{sig}[/yellow]"
        
        # Order Book
        if "orderbook_signal" in results:
            ob = results["orderbook_signal"]
            signal_table.add_row(
                "📕 Order Book",
                signal_color(ob["signal"]),
                f"{ob['strength']:.0f}%"
            )
        
        # Hacim
        if "volume_signal" in results:
            signal_table.add_row(
                "📊 Hacim",
                signal_color(results["volume_signal"]),
                "-"
            )
        
        # İndikatörler
        if "indicator_signal" in results:
            signal_table.add_row(
                "📈 Teknik",
                signal_color(results["indicator_signal"]),
                f"{results.get('indicator_confidence', 0):.0f}%"
            )
        
        # AI
        if "ai_prediction" in results:
            ai = results["ai_prediction"]
            signal_table.add_row(
                "🤖 AI Model",
                signal_color(ai.signal.name),
                f"{ai.confidence:.0f}%"
            )
        
        console.print(signal_table)
        
        # Birleşik Sinyal
        combined = results.get("combined_signal", {})
        signal = combined.get("signal", "NEUTRAL")
        confidence = combined.get("confidence", 0)
        
        signal_emoji = {
            "STRONG_BUY": "🟢🟢",
            "BUY": "🟢",
            "NEUTRAL": "🟡",
            "SELL": "🔴",
            "STRONG_SELL": "🔴🔴"
        }
        
        console.print(Panel.fit(
            f"{signal_emoji.get(signal, '❓')} [bold]{signal}[/bold]\n"
            f"Güven: {confidence:.0f}%",
            title="🎯 Birleşik Sinyal",
            border_style="green" if "BUY" in signal else "red" if "SELL" in signal else "yellow"
        ))
        
        # Ek Metrikler
        if "funding" in results or "long_short_ratio" in results:
            extra_table = Table(title="📈 Ek Metrikler", show_header=False)
            extra_table.add_column("Metrik", style="cyan")
            extra_table.add_column("Değer", justify="right")
            
            if "funding" in results:
                fr = results["funding"]["funding_rate"]
                fr_color = "green" if fr < 0 else "red" if fr > 0.001 else "white"
                extra_table.add_row("Funding Rate", f"[{fr_color}]{fr*100:.4f}%[/{fr_color}]")
            
            if "long_short_ratio" in results:
                ls = results["long_short_ratio"]
                extra_table.add_row("Long/Short", f"{ls['long_short_ratio']:.2f}")
                extra_table.add_row("Long %", f"{ls['long_account']*100:.1f}%")
                extra_table.add_row("Short %", f"{ls['short_account']*100:.1f}%")
            
            if "open_interest" in results:
                oi = results["open_interest"]["open_interest"]
                extra_table.add_row("Open Interest", f"{oi:,.2f} BTC")
            
            console.print(extra_table)
    
    def _print_simple(self, results: dict) -> None:
        """Basit metin çıktısı"""
        print("\n" + "="*50)
        print(f"CryptoAI - {self.symbol}")
        print("="*50)
        
        if "ticker" in results:
            t = results["ticker"]
            print(f"\n💰 Fiyat: ${t['price']:,.2f}")
            print(f"📊 24h Değişim: {t['price_change_percent']:+.2f}%")
        
        if "combined_signal" in results:
            cs = results["combined_signal"]
            print(f"\n🎯 Sinyal: {cs['signal']}")
            print(f"📊 Güven: {cs['confidence']:.0f}%")
        
        print("="*50)
    
    def run_once(self, interval: str = "1h") -> dict:
        """Tek seferlik analiz"""
        print(f"\n🔄 {self.symbol} analiz ediliyor...")
        results = self.analyze(interval=interval)
        self.print_analysis(results)
        return results


def main():
    """CLI giriş noktası"""
    import argparse
    
    parser = argparse.ArgumentParser(description="CryptoAI Trading Signal System")
    parser.add_argument("--symbol", "-s", default="BTCUSDT", help="Trading pair")
    parser.add_argument("--interval", "-i", default="1h", help="Timeframe (1m, 5m, 15m, 1h, 4h, 1d)")
    parser.add_argument("--model", "-m", help="Trained model path")
    
    args = parser.parse_args()
    
    # Uygulama başlat
    app = CryptoAI(symbol=args.symbol, model_path=args.model)
    
    try:
        app.run_once(interval=args.interval)
    except KeyboardInterrupt:
        print("\n\n👋 Çıkış yapılıyor...")
    except Exception as e:
        print(f"\n❌ Hata: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
