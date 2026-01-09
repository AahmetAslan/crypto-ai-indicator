"""
CryptoAI Trading Dashboard
Streamlit ile web arayüzü
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime

# Local imports
import sys
sys.path.insert(0, '.')
from src.data.orderbook import OrderBookAnalyzer
from src.data.volume_analyzer import VolumeAnalyzer
from src.indicators.technical import TechnicalIndicators

# Page config
st.set_page_config(
    page_title="CryptoAI Trading System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #00d4ff, #7b2cbf);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 10px;
        padding: 1rem;
        border: 1px solid #0f3460;
    }
    .signal-buy {
        background: linear-gradient(135deg, #00b894 0%, #00cec9 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
    }
    .signal-sell {
        background: linear-gradient(135deg, #e74c3c 0%, #c0392b 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
    }
    .signal-neutral {
        background: linear-gradient(135deg, #f39c12 0%, #d68910 100%);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)


def generate_sample_data(periods=200):
    """Demo için örnek veri oluşturur"""
    np.random.seed(int(datetime.now().timestamp()) % 1000)
    dates = pd.date_range(end=datetime.now(), periods=periods, freq='h')
    
    # Gerçekçi fiyat hareketi
    base_price = 94000
    returns = np.random.randn(periods) * 0.002  # %0.2 volatilite
    price = base_price * np.exp(np.cumsum(returns))
    
    df = pd.DataFrame({
        "open": price * (1 + np.random.uniform(-0.001, 0.001, periods)),
        "high": price * (1 + np.random.uniform(0.001, 0.005, periods)),
        "low": price * (1 - np.random.uniform(0.001, 0.005, periods)),
        "close": price,
        "volume": np.random.uniform(100, 800, periods),
        "taker_buy_volume": np.random.uniform(40, 400, periods)
    }, index=dates)
    
    return df


def generate_sample_orderbook():
    """Demo için örnek order book"""
    mid_price = 94500 + np.random.uniform(-500, 500)
    
    bids = []
    asks = []
    
    for i in range(20):
        bid_price = mid_price - (i + 1) * 10 - np.random.uniform(0, 5)
        ask_price = mid_price + (i + 1) * 10 + np.random.uniform(0, 5)
        
        # Rastgele whale wall'lar
        bid_qty = np.random.uniform(0.5, 5) if np.random.random() > 0.1 else np.random.uniform(10, 25)
        ask_qty = np.random.uniform(0.5, 5) if np.random.random() > 0.1 else np.random.uniform(10, 25)
        
        bids.append((bid_price, bid_qty))
        asks.append((ask_price, ask_qty))
    
    return {"bids": bids, "asks": asks}


def create_candlestick_chart(df):
    """Mum grafiği oluşturur"""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.7, 0.3]
    )
    
    # Candlestick
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df['open'],
            high=df['high'],
            low=df['low'],
            close=df['close'],
            name='BTCUSDT'
        ),
        row=1, col=1
    )
    
    # EMA'lar
    ema_9 = df['close'].ewm(span=9).mean()
    ema_21 = df['close'].ewm(span=21).mean()
    
    fig.add_trace(
        go.Scatter(x=df.index, y=ema_9, name='EMA 9', line=dict(color='#00d4ff', width=1)),
        row=1, col=1
    )
    fig.add_trace(
        go.Scatter(x=df.index, y=ema_21, name='EMA 21', line=dict(color='#ff6b6b', width=1)),
        row=1, col=1
    )
    
    # Volume
    colors = ['#00b894' if c >= o else '#e74c3c' for o, c in zip(df['open'], df['close'])]
    fig.add_trace(
        go.Bar(x=df.index, y=df['volume'], name='Volume', marker_color=colors),
        row=2, col=1
    )
    
    fig.update_layout(
        template='plotly_dark',
        height=500,
        showlegend=True,
        xaxis_rangeslider_visible=False,
        margin=dict(l=0, r=0, t=30, b=0)
    )
    
    return fig


def create_orderbook_chart(orderbook):
    """Order book derinlik grafiği"""
    bids = sorted(orderbook['bids'], key=lambda x: x[0], reverse=True)
    asks = sorted(orderbook['asks'], key=lambda x: x[0])
    
    bid_prices = [b[0] for b in bids]
    bid_volumes = np.cumsum([b[1] for b in bids])
    
    ask_prices = [a[0] for a in asks]
    ask_volumes = np.cumsum([a[1] for a in asks])
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=bid_prices, y=bid_volumes,
        fill='tozeroy',
        fillcolor='rgba(0, 184, 148, 0.3)',
        line=dict(color='#00b894', width=2),
        name='Bids'
    ))
    
    fig.add_trace(go.Scatter(
        x=ask_prices, y=ask_volumes,
        fill='tozeroy',
        fillcolor='rgba(231, 76, 60, 0.3)',
        line=dict(color='#e74c3c', width=2),
        name='Asks'
    ))
    
    fig.update_layout(
        template='plotly_dark',
        height=300,
        showlegend=True,
        xaxis_title='Fiyat ($)',
        yaxis_title='Kümülatif Hacim (BTC)',
        margin=dict(l=0, r=0, t=30, b=0)
    )
    
    return fig


def main():
    # Header
    st.markdown('<h1 class="main-header">🤖 CryptoAI Trading Signal System</h1>', unsafe_allow_html=True)
    st.markdown(f'<p style="text-align: center; color: #888;">BTCUSDT Perpetual | {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Ayarlar")
        timeframe = st.selectbox("Zaman Dilimi", ["1h", "4h", "1d", "15m", "5m"])
        st.button("🔄 Yenile", type="primary", use_container_width=True)
        
        st.divider()
        st.markdown("### 📊 Durum")
        st.info("Demo modunda çalışıyor")
        st.caption("Binance API bağlantısı için VPN gerekebilir")
    
    # Veri oluştur
    df = generate_sample_data(200)
    orderbook = generate_sample_orderbook()
    
    # Analizler
    ob_analyzer = OrderBookAnalyzer()
    ob_metrics = ob_analyzer.analyze(orderbook)
    ob_signal = ob_analyzer.get_imbalance_signal()
    
    vol_analyzer = VolumeAnalyzer()
    vol_metrics = vol_analyzer.analyze(df)
    vol_signal = vol_analyzer.get_signal(df)
    
    indicators = TechnicalIndicators()
    ind_signals = indicators.get_signals(df)
    combined_signal, confidence = indicators.get_combined_signal(df)
    
    # Ana sinyal
    signal_class = "signal-buy" if "BUY" in combined_signal else "signal-sell" if "SELL" in combined_signal else "signal-neutral"
    signal_emoji = "🟢" if "BUY" in combined_signal else "🔴" if "SELL" in combined_signal else "🟡"
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown(f'''
        <div class="{signal_class}">
            {signal_emoji} {combined_signal}<br>
            <span style="font-size: 1rem;">Güven: {confidence:.0f}%</span>
        </div>
        ''', unsafe_allow_html=True)
    
    st.divider()
    
    # Metrikler
    col1, col2, col3, col4 = st.columns(4)
    
    current_price = df['close'].iloc[-1]
    prev_price = df['close'].iloc[-2]
    price_change = (current_price - prev_price) / prev_price * 100
    
    with col1:
        st.metric("💰 Fiyat", f"${current_price:,.2f}", f"{price_change:+.2f}%")
    with col2:
        st.metric("📊 24h Hacim", f"{df['volume'].sum():,.0f} BTC")
    with col3:
        st.metric("⚖️ Imbalance", f"{ob_metrics.imbalance:+.1%}")
    with col4:
        st.metric("📈 Buy/Sell", f"{vol_metrics.buy_sell_ratio:.2f}")
    
    st.divider()
    
    # Grafikler
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("📈 Fiyat Grafiği")
        fig = create_candlestick_chart(df.tail(100))
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.subheader("📕 Order Book")
        fig = create_orderbook_chart(orderbook)
        st.plotly_chart(fig, use_container_width=True)
        
        # Whale Walls
        if ob_metrics.whale_walls:
            st.markdown("### 🐋 Whale Walls")
            for wall in ob_metrics.whale_walls[:5]:
                emoji = "🟢" if wall['side'] == 'BID' else "🔴"
                st.markdown(f"{emoji} **${wall['price']:,.0f}** - {wall['quantity']:.1f} BTC")
    
    st.divider()
    
    # Sinyal Detayları
    st.subheader("📊 Sinyal Detayları")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 📈 Teknik İndikatörler")
        for name, sig in ind_signals.items():
            emoji = "🟢" if sig.signal == "BUY" else "🔴" if sig.signal == "SELL" else "🟡"
            st.markdown(f"{emoji} **{name}**: {sig.signal} ({sig.strength:.0f}%)")
    
    with col2:
        st.markdown("### 📕 Order Book")
        st.markdown(f"**Mid Price**: ${ob_metrics.mid_price:,.2f}")
        st.markdown(f"**Spread**: {ob_metrics.spread:.4f}%")
        st.markdown(f"**Bid Volume**: {ob_metrics.bid_volume:.2f} BTC")
        st.markdown(f"**Ask Volume**: {ob_metrics.ask_volume:.2f} BTC")
        ob_emoji = "🟢" if ob_signal['signal'] == "BUY" else "🔴" if ob_signal['signal'] == "SELL" else "🟡"
        st.markdown(f"{ob_emoji} **Sinyal**: {ob_signal['signal']} ({ob_signal['strength']:.0f}%)")
    
    with col3:
        st.markdown("### 📊 Hacim Analizi")
        st.markdown(f"**Toplam**: {vol_metrics.total_volume:.2f} BTC")
        st.markdown(f"**Buy Volume**: {vol_metrics.buy_volume:.2f} BTC")
        st.markdown(f"**Sell Volume**: {vol_metrics.sell_volume:.2f} BTC")
        st.markdown(f"**Volume Spike**: {'🔥 EVET' if vol_metrics.volume_spike else 'Hayır'}")
        vol_emoji = "🟢" if "BUY" in vol_signal.value else "🔴" if "SELL" in vol_signal.value else "🟡"
        st.markdown(f"{vol_emoji} **Sinyal**: {vol_signal.value}")
    
    # Footer
    st.divider()
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        ⚠️ Bu yazılım eğitim amaçlıdır. Yatırım tavsiyesi değildir.<br>
        Made with ❤️ by CryptoAI
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
